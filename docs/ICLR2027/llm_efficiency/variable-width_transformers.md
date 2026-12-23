---
title: >-
  [Paper Note] Variable-Width Transformers
description: >-
  [ICLR 2027][LLM Efficiency][Variable-Width Transformers] Introduces the X-shaped variable-width ><former with parameter-free residual carry-forward, outperforming parameter-matched constant-width LMs across 200M–3B scales while cutting loss-matched FLOPs by 22% and KV cache by 15%.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Variable-Width Transformers
  - Residual Stream
  - Scaling Laws
  - KV Cache
date: 2026-12-18
content_hash: 990b681cde981095
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/) for clean math rendering, diagrams, and cross-venue search.

# Variable-Width Transformers

**Conference**: ICLR 2027  
**arXiv**: [2606.18246](https://arxiv.org/abs/2606.18246)  
**OpenReview**: [https://openreview.net/forum?id=6pbC57phxh](https://openreview.net/forum?id=6pbC57phxh)  
**Code**: [https://github.com/ZhaofengWu/variable-width-transformers](https://github.com/ZhaofengWu/variable-width-transformers)  
**Area**: LLM Efficiency  
**Keywords**: variable-width transformer, nonuniform capacity allocation, residual stream resizing, scaling laws, KV cache efficiency  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/](https://en.papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/)  

## TL;DR
This paper challenges the constant-width assumption in Transformer language models by proposing an $\times$-shaped variable-width architecture (`><former`) with parameter-free residual carry-forward, consistently beating parameter-matched uniform baselines from 200M dense to 3B/1B MoE models while reducing loss-matched FLOPs by 22% and KV cache memory/I/O by 15%.

## Background & Motivation
Research on scaling Transformer language models has extensively examined global depth-to-width ratios, yet it almost universally preserves an implicit assumption: once a hidden dimension $d$ is chosen, every Transformer block receives the exact same width and parameter budget. However, interpretability and layer-pruning studies show that different depths serve distinct computational roles, and deep uniform-width LMs frequently develop "compression valleys" in their middle layers—where representational entropy collapses toward zero and large fractions of hidden dimensions go under-utilized—suggesting that uniform allocation across depth is suboptimal.

Varying the full hidden dimension across layers poses two concrete challenges. First, prior work on layerwise capacity allocation (such as OpenELM or studies reallocating only FFN intermediate widths) adjusted internal multipliers rather than the full block width, and even suggested concentrating more compute in the middle layers; what depth-wise profile is optimal when resizing the entire block remained open. Second, changing hidden dimensions between adjacent layers breaks the standard identity skip connection, and naive fixes such as learned projection matrices or simple zero-padding either introduce projection bottlenecks and training instability or discard information from wider earlier layers.

By systematically comparing $\vee$, $\wedge$, $\Diamond$, and $\times$ width profiles under fixed depth and parameter budgets, this work finds that a counterintuitive $\times$-shaped profile—wide early and late layers with a narrow middle bottleneck—consistently wins. **Core idea: build an $\times$-shaped variable-width Transformer (`><former`) coupled with a parameter-free fixed-residual carry-forward mechanism that lets inactive coordinates bypass narrower blocks, simultaneously lowering average layer width (for strict FLOP and KV cache savings) and mitigating middle-layer representation collapse.**

## Method

### Overall Architecture
Unlike a standard Transformer that keeps a constant width $d$ across all $L$ layers, `><former` assigns each layer $\ell \in [1, L]$ its own width $d_\ell$ and connects adjacent blocks via a parameter-free resizing map $f^\ell: \mathbb{R}^{d_{\ell-1}} \to \mathbb{R}^{d_\ell}$ such that $\mathbf{x}^\ell = \mathcal{B}^\ell(f^\ell(\mathbf{x}^{\ell-1})) + f^\ell(\mathbf{x}^{\ell-1})$. Input and output embeddings remain at the baseline width $d$, while layer widths narrow geometrically from wide early layers down to a bottleneck in the later middle (default $\ell^* = 0.75L$, $d_{\ell^*} = 0.3d$) and then expand geometrically back to a symmetric final layer width. Conceptually, the model operates on a single wide global residual stream of width $\max_\ell d_\ell$, where each block reads from and writes to only its active prefix slice while untouched coordinates pass straight through to wider downstream layers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Embeddings<br/>(baseline width d)"] --> B["Parameter-Matched X-Shaped Width Schedule<br/>Set layer widths d₁…d_L (default 0.75L, 0.3d)"]
    B --> C["Parameter-Free Residual Carry-Forward<br/>Truncate on shrink · Restore prior coords on expand"]
    C --> D["Quadratic-vs-Linear Scaling Efficiency<br/>Smaller mean width cuts attention FLOPs & KV cache"]
    D --> E["Truncate final residual to width d & predict logits"]
```

### Key Designs

**1. Parameter-Matched X-Shaped Width Schedule: finding a scale-transferable nonuniform profile under a fixed budget**

To avoid tuning $L$ separate layer widths at every model scale, the authors parameterize the width trajectory by two relative ratios—the bottleneck layer index $\ell^* = r_\ell L$ and bottleneck width $d_{\ell^*} = r_d d$—together with symmetric endpoints $d_1 = d_L = \bar{d}$. Widths evolve geometrically on each side of the bottleneck, shrinking by $\alpha^- < 1$ for $\ell \le \ell^*$ and expanding by $\alpha^+ > 1$ for $\ell > \ell^*$ (preliminary experiments showed geometric schedules outperform arithmetic ones). Endpoint symmetry fixes $\alpha^+ = (\alpha^-)^{-\frac{\ell^*-1}{L-\ell^*}}$, reducing the entire shape to a single decay rate $\alpha^-$. Across 500M-scale sweeps over $\times$, $\Diamond$, $\vee$, and $\wedge$ shapes, the $\times$ shape consistently achieves the lowest language modeling loss, and the ratio parameterization yields remarkably similar loss landscapes across 200M, 500M, and 1B models, leading to the default recipe $\ell^* = 0.75L, d_{\ell^*} = 0.3d$.

To match the exact effective parameter count of a constant-width baseline while keeping embeddings fixed at width $d$, the derivation accounts for the unused boundary weights $(3+E)\bar{d}(\bar{d}-d)$ in the first-layer QKV projection and last-layer MLP down-projection whenever $\bar{d} > d$. Equating valid parameters yields a quadratic equation in $\bar{d}$ for any candidate $\alpha^-$, and a 1D numerical solver finds the $\alpha^-$ whose bottleneck hits $d_{\ell^*}$. Each resulting continuous width is rounded post-hoc to the nearest multiple of 32 (16 attention heads $\times$ 2 for RoPE compatibility).

**2. Parameter-Free Residual Carry-Forward: resizing across layers without projection bottlenecks or instability**

Resizing hidden states between variable-width blocks is critical because naive learned projections distort the skip path and degrade or destabilize training, while pure zero-padding discards high-dimensional features already computed by wider early layers. `><former` instead uses a deterministic, parameter-free carry-forward scheme: when shrinking ($d_\ell < d_{\ell-1}$), it simply slices the active prefix $\mathbf{x}[:d_\ell]$; when expanding ($d_\ell > d_{\ell-1}$), it restores every coordinate $i \in \{1, \dots, d_\ell\}$ from the most recent prior layer that actively processed it:

$$[f^\ell(\mathbf{x}^{\ell-1})]_i = [\mathbf{x}^{\ell'}]_i, \quad \ell' = \max\{\tilde{\ell} < \ell \mid d_{\tilde{\ell}} \ge i\}$$

Whenever no prior layer had width $\ge i$ (such as entering a wider first layer from width-$d$ embeddings), the missing coordinates are zero-padded; correspondingly, the final layer's MLP residual connection is truncated back to $d$. Equivalently, the network maintains a fixed global residual stream as wide as its widest layer, where narrower middle layers operate on a prefix slice and let inactive coordinates bypass untouched. This expands effective residual capacity without introducing the learned multi-stream mixing matrices that cause large-scale instability in Hyper-Connections.

**3. Quadratic-vs-Linear Scaling Efficiency: strict compute and KV cache savings plus bottleneck regularization**

A built-in advantage of nonuniform width allocation is that matching parameter count mathematically guarantees lower attention compute and smaller KV cache memory. Because per-layer parameters are dominated by linear projections (QKV, output, and MLP) that scale quadratically ($P_\ell \approx K d_\ell^2$), matching a constant-width baseline of dimension $d$ enforces $\frac{1}{L}\sum_{\ell=1}^L d_\ell^2 = d^2$. Since the layer widths are non-constant, the mean-square inequality guarantees a strictly smaller average width:

$$\left(\frac{1}{L}\sum_{\ell=1}^L d_\ell\right)^2 < \frac{1}{L}\sum_{\ell=1}^L d_\ell^2 = d^2 \implies \frac{1}{L}\sum_{\ell=1}^L d_\ell < d$$

Under parameter matching, dense linear-projection FLOPs per token remain identical to the baseline, whereas attention dot-product FLOPs ($\propto N^2 d_\ell$), inference KV cache size, and activation I/O all scale linearly with $d_\ell$ and are therefore strictly reduced. Beyond raw efficiency, the narrow middle layers act as a physical information bottleneck and structural regularizer, forcing the model to distribute energy more evenly across MLP neurons and residual dimensions instead of collapsing into a low-rank subspace.

### Loss & Training
All models are pretrained from scratch on DCLM using standard causal language modeling cross-entropy loss with sequence length 4096 and OpenAI's `cl100k_base` tokenizer. Every scale is trained to 2.5$\times$ Chinchilla-optimal tokens ($50\times$ parameters: 10B for 200M, 25B for 500M, 50B for 1B, and 100B for both 2B dense and 3B/1B MoE). Training uses bfloat16 precision, SwiGLU activations, bias-free linear projections, and maximal update parametrization ($\mu$P) with AdamW ($\text{lr}=10^{-2}$, $\beta=(0.9, 0.95)$, weight decay 0.1, $\epsilon=10^{-10}$), ~8% linear warmup, and power decay. For the 3B total / 1B active MoE (40 layers, 22 experts with top-3 routing, MLP intermediate size 512), matching total parameters leaves `><former` with 3% fewer active parameters than the baseline.

## Key Experimental Results

### Main Results

Across all dense scales (200M to 2B) and the 3B/1B MoE model, `><former` consistently achieves lower pretraining loss while requiring fewer training FLOPs and a smaller average layer width (proportional to KV cache size):

| Model Size | Architecture | Pretraining Loss ($\downarrow$) | Training FLOPs (PFLOP/s-days) | Avg Layer Width ($\propto$ KV Cache) |
|------------|--------------|---------------------------------|-------------------------------|--------------------------------------|
| 200M (16L, $d=640$) | Transformer | 3.452 | 0.18 | 640 |
| 200M (16L) | `><former` | **3.430** | **0.17** (-3.2%) | **576** (-10.0%) |
| 500M (24L, $d=960$) | Transformer | 3.138 | 1.11 | 960 |
| 500M (24L) | `><former` | **3.099** | **1.07** (-3.7%) | **855** (-11.0%) |
| 1B (32L, $d=1280$) | Transformer | 2.926 | 4.52 | 1280 |
| 1B (32L) | `><former` | **2.890** | **4.41** (-2.6%) | **1145** (-10.5%) |
| 2B (40L, $d=1600$) | Transformer | 2.751 | 16.92 | 1600 |
| 2B (40L) | `><former` | **2.726** | **16.49** (-2.5%) | **1426** (-10.9%) |
| 3B/1B MoE (40L, $d=1600$) | Transformer | 2.726 | 10.13 | 1600 |
| 3B/1B MoE (40L) | `><former` | **2.710** | **9.66** (-4.6%) | **1426** (-10.9%) |

On zero-shot downstream benchmarks (`lm-evaluation-harness`), the 2B dense `><former` leads on most NLU tasks and both perplexity benchmarks, while the MoE `><former` improves both perplexities and ties average NLU accuracy despite 3% fewer active parameters:

| Model | ARC-C | ARC-E | BoolQ | HellaSwag | PIQA | SciQ | WinoGrande | 11-Task NLU Avg ($\uparrow$) | LAMBADA PPL ($\downarrow$) | WikiText PPL ($\downarrow$) |
|-------|-------|-------|-------|-----------|------|------|------------|------------------------------|----------------------------|-----------------------------|
| 2B constant-width | 33.0 | 59.5 | 59.4 | 55.9 | 73.3 | 79.5 | 57.0 | 56.1 | 8.18 | 16.96 |
| 2B `><former` | **34.4** | **63.3** | **60.9** | **57.9** | **74.4** | **82.0** | **60.2** | **57.2** | **7.43** | **16.32** |
| 3B/1B MoE baseline | **33.7** | **62.2** | **63.0** | 57.3 | 74.8 | **83.9** | 55.6 | 57.8 | 7.78 | 16.36 |
| 3B/1B MoE `><former` | 33.2 | 61.0 | 59.5 | **58.7** | **75.2** | 80.2 | **60.1** | 57.8 | **7.45** | **15.98** |

### Ablation Study

Comparing dimension-expansion strategies at the 500M scale (each taking the best loss across a hyperparameter sweep) confirms that carrying forward truncated coordinates from prior layers is essential:

| Config | Pretraining Loss ($\downarrow$) | Note |
|--------|---------------------------------|------|
| Carry-forward (ours) | **3.099** | Copies inactive coordinates from the most recent active layer; best overall |
| Zero Padding | 3.124 | Pads expanded dimensions with zeros; beats baseline but +0.025 worse than carry-forward |
| Constant-width baseline | 3.138 | Standard uniform-width Transformer |
| Projection | 3.150 | Learned linear projection for extra dims underperforms baseline; predicting full layer diverges |

### Key Findings
- **Scaling-law gains hold and slightly steepen**: Fitted power-law curves for loss vs. FLOPs and average layer width show that `><former` reaches the 2B constant-width baseline's loss (2.751) using only 77.8% of the FLOPs (-22.2%) and 85.1% of the average layer width (-14.9% KV cache and I/O), with both a lower intercept and a slightly steeper scaling exponent.
- **Counterintuitive shape and transferable ratios**: In the 500M shape sweep over $\times$, $\Diamond$, $\vee$, and $\wedge$, the $\times$ profile clearly outperforms all alternatives—contrary to the authors' initial intuition favoring a wider-middle $\Diamond$ shape—and the relative parameterization $(r_\ell, r_d) = (0.75, 0.3)$ transfers cleanly across 200M–1B scales.
- **Mitigated middle-layer collapse and better MLP utilization**: On the WikiText-2 validation split (2B models), the constant-width baseline's width-normalized MLP Participation Ratio collapses below 5% around layer 10 alongside a near-zero normalized matrix entropy "compression valley" in the residual stream; `><former` instead sustains ~1,000 effective MLP dimensions in middle layers, achieves more balanced marginal dimension utilization, and maintains higher residual matrix entropy through the bottleneck and final layers.
- **Smoother predictive dynamics under the logit lens**: `><former` assigns higher target-token probability and lower decoded-distribution entropy through early-to-middle layers while exhibiting lower layer-to-layer symmetrized KL divergence, meaning token predictions evolve more smoothly across depth before concentrating rapidly in the final layers.

## Highlights & Insights
- **Counterintuitive $\times$-shaped capacity profile backed by mechanistic evidence**: Challenging the assumption that semantic middle layers deserve more width, the paper shows empirically that narrowing the middle works best for full-block width allocation and links the gain directly to preventing middle-layer representation collapse.
- **Minimalist, zero-parameter residual carry-forward**: Slicing prefixes and copying bypassed coordinates from the most recent active layer solves cross-layer dimension mismatch with zero extra parameters, outperforming both zero-padding and learned projections while avoiding training instability.
- **Mathematically guaranteed efficiency from quadratic-vs-linear scaling**: By exploiting the inequality between arithmetic mean and root-mean-square under parameter matching, the architecture guarantees lower attention FLOPs, KV cache footprint, and activation I/O by construction.
- **Broad transferability across backbones**: Because the mechanism relies only on residual-stream slicing and geometric width scheduling, it already extends seamlessly to MoE LMs and could transfer to Vision Transformers, Diffusion Transformers (DiTs), or multimodal backbones.

## Limitations & Future Work
- **Systems and parallelism overhead (acknowledged by the authors)**: Heterogeneous per-layer widths require shape-specialized kernels and fused slicing/copying/padding ops to avoid extra kernel-launch overhead, and they complicate load balancing under standard tensor and pipeline parallelism; consequently, the paper reports theoretical FLOPs and KV cache size rather than wall-clock speedups.
- **Scale and long-context regimes remain untested**: Experiments top out at 2B dense / 3B MoE models and 4096-token contexts, leaving open how the gains behave at tens of billions of parameters, ultra-long contexts (where linear-in-width attention and KV cache costs dominate even more), and post-training reasoning workloads.
- **Piecewise-constant bucketed schedules as a practical bridge**: The current schedule enforces symmetric endpoints ($d_1 = d_L$) and smooth per-layer width changes; quantizing the $\times$ profile into 3–4 discrete width buckets could retain most of the quality and KV-cache gains while greatly simplifying kernel optimization and pipeline partitioning.

## Related Work & Insights
- **vs OpenELM / Ikeda et al. (2025)**: Prior layerwise-scaling studies vary only attention-head counts or FFN intermediate multipliers (with Ikeda et al. finding middle-heavy FFN allocation beneficial). This paper varies the full block hidden dimension via a fixed global residual stream, uncovering an opposite $\times$-shaped optimum while also shrinking the KV cache.
- **vs Funnel-Transformer / Hourglass Transformer / Perceiver**: Those architectures introduce bottlenecks along the **sequence-length** axis by downsampling and upsampling tokens or latent slots. `><former` preserves full token length and places the bottleneck along the **channel/hidden-width** axis, making the two directions orthogonal and potentially composable.
- **vs Hyper-Connections (HC / mHC)**: Both expand effective residual-stream capacity beyond a single block width, but HC relies on learned mixing matrices across multiple streams (which can destabilize large-scale training without manifold constraints). `><former` achieves wider effective residual capacity deterministically via slicing and carry-forward with zero extra parameters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Challenges the deeply ingrained uniform-width Transformer default with a clean parameter-free $\times$-shaped design, a tight efficiency proof, and compelling representation-collapse analyses.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 200M–2B dense and 3B/1B MoE pretraining, shape and resizing ablations, fitted scaling laws, and three mechanistic analyses, though real-hardware wall-clock benchmarks are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, mathematically clear, candid about counterintuitive findings and systems caveats, and easy to follow from motivation to analysis.
- Value: ⭐⭐⭐⭐☆ Opens an underexplored architectural degree of freedom for resource-optimal LLM scaling and KV-cache reduction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2026\] Beyond Fixed: Training-Free Variable-Length Denoising for Diffusion Large Language Models](../../ICLR2026/llm_efficiency/beyond_fixed_training-free_variable-length_denoising_for_diffusion_large_languag.md)
- [\[ICLR 2026\] Reconstructing KV Caches with Cross-Layer Fusion for Enhanced Transformers](../../ICLR2026/llm_efficiency/reconstructing_kv_caches_with_cross-layer_fusion_for_enhanced_transformers.md)
- [\[ICLR 2026\] STEM: Scaling Transformers with Embedding Modules](../../ICLR2026/llm_efficiency/stem_scaling_transformers_with_embedding_modules.md)

</div>

<!-- RELATED:END -->
