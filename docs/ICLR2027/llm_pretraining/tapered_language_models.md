---
title: >-
  [Paper Note] Tapered Language Models
description: >-
  [ICLR 2027][Pretraining][Tapered Language Models] Monotonically tapering MLP intermediate width across depth with a cosine 1.50->0.50 schedule improves perplexity and commonsense reasoning across four LM architectures at matched parameters and FLOPs.
tags:
  - ICLR 2027
  - Pretraining
  - Tapered Language Models
  - Depth-Aware Capacity Allocation
  - MLP Width Scheduling
date: 2026-12-19
content_hash: 44a9ba88b4d54600
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Tapered Language Models

**Conference**: ICLR 2027  
**arXiv**: [2606.23670](https://arxiv.org/abs/2606.23670)  
**OpenReview**: [https://openreview.net/forum?id=6AW6w2aEoB](https://openreview.net/forum?id=6AW6w2aEoB)  
**Area**: LLM Pretraining  
**Keywords**: Tapered Language Models, Depth-Aware Capacity Allocation, MLP Width Scheduling, Residual Stream Analysis, Pretraining Architecture  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/](https://en.papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/)  

## TL;DR
This paper introduces Tapered Language Models (TLMs), an architectural principle that monotonically tapers per-layer MLP intermediate width from wider early layers to narrower late layers via a cosine schedule under a fixed parameter and FLOP budget, consistently improving perplexity and commonsense reasoning across four LM architectures and three model scales.

## Background & Motivation
Modern language models vary widely in their token-mixing mechanisms—spanning standard softmax Transformers, gated attention, linear recurrent and state-space models (e.g., Mamba, RWKV, xLSTM), and test-time memory architectures (e.g., Titans, Hope-attention)—yet almost all inherit the same structural chassis: a stack of $L$ identical blocks combining a token mixer with a feed-forward network (MLP). Since the original Transformer, distributing parameters uniformly across depth has remained an unexamined default even as models scaled by orders of magnitude.

A growing body of independent evidence contradicts this uniformity assumption. Early-exit and layer-skipping studies show that the residual stream often converges to its final prediction well before the last layer; structured redundancy analyses (such as ShortGPT and layer-pruning work) find that deeper layers can be removed with minimal degradation; and interpretability studies indicate that lower MLPs capture shallow syntactic patterns while upper layers primarily refine semantics. This creates a clear architectural tension: if effective representational demand decays with depth, keeping the parameter-dominant MLP width flat across all layers starves early layers while leaving late-layer capacity underutilized.

A controlled three-block experiment on a 440M Transformer confirms this asymmetry at a fixed parameter budget: front-loading MLP width (wider-early) lowers validation perplexity by 0.32 points relative to the uniform baseline (15.96 vs. 16.28), whereas back-loading (wider-late) degrades it sharply to 17.29 and middle-loading worsens it to 16.61. Capacity is not a passive resource to be spread evenly across depth. **Core idea: under a strictly fixed parameter and FLOP budget, monotonically taper per-layer MLP intermediate width across depth using a smooth cosine decay (wider early, narrower late) so that parameter capacity aligns with each layer's actual contribution of novel information to the residual stream.**

## Method

### Overall Architecture
Tapered Language Models (TLMs) keep the residual stream dimension, attention head count, key-value dimensions, and token-mixing modules completely unchanged across an $L$-layer decoder stack, replacing only the constant MLP intermediate dimension $d_{\text{ff}}^{\text{baseline}}$ with a monotonically decreasing per-layer width $d_{\text{ff}}(l)$. Subject to exact mean-width preservation—which preserves both total parameter count and total training/inference FLOPs—the method computes per-layer widths via a smooth decay schedule, rounds them to hardware-friendly multiples of 16, and trains the resulting backbone end-to-end under standard causal language modeling. To explain why front-loading works, the authors further introduce a layer-wise novelty metric based on residual-stream cosine alignment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Uniform Backbone<br/>L layers × fixed MLP width"] --> B["Fixed-Budget Monotonic Depth Tapering<br/>mean-preserving constraint + front-loaded width"]
    B --> C["Smooth Decay Schedules and Hardware-Aligned Width Allocation<br/>cosine 1.50→0.50 + multiple-of-16 rounding"]
    C --> D["Standard Pretraining & Multi-Architecture Evaluation<br/>Transformer / Gated / Hope / Titans"]
    A -.-> E["Layer-Wise Novelty Measurement and Residual Alignment Analysis<br/>cosine similarity of layer updates vs. residual stream"]
    E -.->|mechanistic justification| B
```

### Key Designs

**1. Fixed-Budget Monotonic Depth Tapering: replacing uniform capacity with front-loaded allocation**

Each decoder block updates the residual stream through a token-mixing module $\mathcal{M}_l$ followed by an MLP $\mathcal{F}_l$. For both vanilla FFNs ($2 d d_{\text{ff}}$ parameters) and gated variants like SwiGLU ($3 d d_{\text{ff}}$ parameters), parameter count and forward/backward FLOPs scale linearly with the intermediate width $d_{\text{ff}}$. Moreover, $d_{\text{ff}}$ is decoupled from the residual dimension $d$ and the token mixer interface, allowing clean intervention across disparate architectures. TLM instantiates depth-wise tapering on MLP width by enforcing monotonic decay with an exact mean-preservation constraint:

$$
d_{\text{ff}}(l+1) \le d_{\text{ff}}(l)\quad (\forall l), \qquad \frac{1}{L}\sum_{l=0}^{L-1} d_{\text{ff}}(l) = d_{\text{ff}}^{\text{baseline}}
$$

Because per-layer cost is linear in $d_{\text{ff}}(l)$, holding the average width equal to $d_{\text{ff}}^{\text{baseline}}$ preserves total parameters and total FLOPs simultaneously—shifting compute from underutilized late layers to feature-intensive early layers at zero extra cost. Although the principle generalizes to attention heads, KV dimensions, recurrent state sizes, or MoE expert counts, MLP width is the largest and cleanest single axis to isolate first.

**2. Smooth Decay Schedules and Hardware-Aligned Width Allocation: removing sharp transitions while staying accelerator-friendly**

While the motivating three-block partition proves front-loading helps, it introduces abrupt jumps between layer groups. TLM generalizes this into continuous schedules parameterized by start width $d_{\text{start}}$ and end width $d_{\text{end}}$ ($d_{\text{start}} > d_{\text{end}}$), comparing Linear, Cosine, and Sigmoid ($k=10$) decays. Linear decay drops at a constant rate with no endpoint plateaus; Sigmoid concentrates the transition around the midpoint, creating a near-binary split; Cosine strikes the geometric middle ground with soft plateaus at both ends and a gradual mid-stack transition engaging a broader spectrum of widths:

$$
d_{\text{ff}}(l) = d_{\text{end}} + \frac{d_{\text{start}} - d_{\text{end}}}{2}\left(1 + \cos\frac{\pi l}{L-1}\right)
$$

For practical accelerator efficiency, every scheduled width is rounded to the nearest multiple of 16. The first and last layer widths are pinned exactly to $d_{\text{start}}$ and $d_{\text{end}}$, while interior widths are adjusted in 16-unit increments to satisfy the budget-preservation constraint exactly without breaking monotonic non-increasing order.

**3. Layer-Wise Novelty Measurement and Residual Alignment Analysis: explaining late-layer MLP redundancy**

To uncover why front-loading improves modeling while back-loading hurts, the authors measure how much novel direction each layer writes into the residual stream of uniformly parameterized pretrained models. Letting $h_l$ denote the unnormalized residual entering block $l$, $z_l = h_l + \mathcal{M}_l(h_l)$ the post-mixer state, and $h_{l+1} = z_l + \mathcal{F}_l(z_l)$ the block output, they compute token-averaged cosine similarities for both the full block update and the isolated MLP update against $h_l$:

$$
\rho_l^{\text{block}} = \cos\bigl(h_{l+1} - h_l,\, h_l\bigr), \qquad \rho_l^{\text{MLP}} = \cos\bigl(\mathcal{F}_l(z_l),\, h_l\bigr)
$$

Using the shared unnormalized reference $h_l$ avoids directional distortion from LayerNorm inside $z_l$. Values near $\rho \approx 0$ indicate writing orthogonal new features, whereas rising $\rho > 0$ signals merely reinforcing directions already present in the residual stream. Evaluated on 2048 WikiText-2 tokens across the GPT-2 family (124M to 1.5B, omitting boundary layers), both metrics dip in early-middle layers and climb steadily through the second half of the network, with $\rho_l^{\text{MLP}}$ exhibiting a tighter positive Pearson correlation with depth ($r \in [0.49, 0.71]$ vs. $r \in [0.27, 0.71]$ for full blocks). Tapering directly matches this empirical profile by trimming hidden width where updates are most aligned with the residual and reallocating it to early layers that still compute orthogonal features.

### Loss & Training
Models are pretrained from scratch with standard autoregressive cross-entropy loss and no auxiliary objectives. All runs use the Llama 3 tokenizer (32K vocabulary) and a 4K sequence length, training 440M, 760M, and 1.3B models on 30B, 50B, and 100B tokens, respectively. Optimization uses AdamW with cosine learning-rate annealing (peak LR $4\times 10^{-4}$), weight decay 0.1, and a global batch size of 0.5M tokens. Every hyperparameter is held identical between uniform baselines and tapered variants.

## Key Experimental Results

### Main Results
The cosine schedule with $d_{\text{start}}/d_{\text{end}} = 1.50/0.50$ selected on the 440M Transformer is transferred **unchanged** to four architectures with distinct token mixers (Transformer++, Gated Attention, Hope-attention, and Titans) at 760M (50B tokens) and 1.3B (100B tokens). Evaluation covers out-of-distribution perplexity (WikiText, LAMBADA) and mean accuracy across eight commonsense reasoning benchmarks (LAMBADA acc, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, SIQA, BoolQ).

| Scale / Architecture | WikiText ppl ↓ | LAMBADA ppl ↓ | 8-Task Commonsense Avg. ↑ | Avg. Gain |
|----------------------|----------------|---------------|---------------------------|-----------|
| 760M Transformer++ (Uniform) | 21.86 | 22.29 | 52.25 | — |
| 760M Transformer++ + Tapered | **21.42** | **21.25** | **52.84** | +0.59 |
| 760M Gated Attention (Uniform) | 20.74 | 21.85 | 52.61 | — |
| 760M Gated Attention + Tapered | **19.98** | **21.44** | **52.88** | +0.27 |
| 760M Hope-attention (Uniform) | 20.62 | 21.29 | 53.69 | — |
| 760M Hope-attention + Tapered | **20.50** | **21.07** | **54.05** | +0.36 |
| 760M Titans (Uniform) | 21.58 | 23.09 | 52.30 | — |
| 760M Titans + Tapered | **20.77** | **22.92** | **53.29** | +0.99 |
| 1.3B Transformer++ (Uniform) | 17.39 | 17.62 | 56.05 | — |
| 1.3B Transformer++ + Tapered | **17.17** | **16.93** | **56.38** | +0.33 |
| 1.3B Gated Attention (Uniform) | 16.03 | 14.26 | 56.51 | — |
| 1.3B Gated Attention + Tapered | **15.92** | **14.11** | **56.80** | +0.29 |
| 1.3B Hope-attention (Uniform) | **15.91** | 15.48 | 56.95 | — |
| 1.3B Hope-attention + Tapered | 15.94 | **14.92** | **57.05** | +0.10 |
| 1.3B Titans (Uniform) | 16.05 | 14.19 | 56.73 | — |
| 1.3B Titans + Tapered | **15.76** | **14.04** | **57.08** | +0.35 |

In addition, Appendix A evaluates long-context retrieval on Needle-in-a-Haystack (S-NIAH-1/2/3 and MQ-NIAH at 4K, 8K, and 16K context lengths). Tapered models match or outperform uniform baselines across the board, with the largest gains appearing in the hardest low-accuracy cells (e.g., Titans improves from 18.2 to 20.4 on 16K S-NIAH-3 and from 19.2 to 21.0 on 8K MQ-NIAH).

### Ablation Study
Full $5 \times 3$ sweep of taper ratios and decay schedules on the 440M Transformer (uniform baseline in-distribution validation perplexity = **16.28**), with matched parameters and FLOPs across all 15 runs:

| Taper Range ($\times d_{\text{ff}}^{\text{baseline}}$) | Cosine ppl ↓ ($\Delta$) | Linear ppl ↓ ($\Delta$) | Sigmoid ppl ↓ ($\Delta$) | Note |
|--------------------------------------------------------|--------------------------|--------------------------|--------------------------|------|
| $1.25 \rightarrow 0.75$ | 15.18 (-1.10) | 15.96 (-0.32) | 16.44 (+0.16) | Mild redistribution leaves gains on the table |
| $1.375 \rightarrow 0.625$ | 14.59 (-1.69) | 15.80 (-0.48) | 16.44 (+0.16) | Cosine leads decisively |
| **$1.50 \rightarrow 0.50$** | **14.44 (-1.84)** | 15.96 (-0.32) | 16.12 (-0.16) | Cosine reaches U-shaped minimum |
| $1.625 \rightarrow 0.375$ | 14.59 (-1.69) | 15.64 (-0.64) | 15.96 (-0.32) | Late layers begin to starve under Cosine |
| $1.75 \rightarrow 0.25$ | 15.49 (-0.79) | 16.28 (0.00) | 17.12 (+0.84) | Over-aggressive tapering hurts Sigmoid severely |

In the motivating three-block equal-budget ablation on the same 440M Transformer (uniform = 16.28), wider-early reaches **15.96** (-0.32), wider-middle degrades to 16.61 (+0.33), and wider-late degrades sharply to 17.29 (+1.01).

### Key Findings
- **Schedule geometry strictly governs performance**: Across every taper range, Cosine beats Linear which beats Sigmoid; even Cosine's worst setting (15.49) outperforms Linear's best (15.64), showing that soft endpoint plateaus plus a gradual mid-stack decay are critical.
- **Clean U-shaped trade-off over taper ratio**: Cosine bottoms out at $1.50 \rightarrow 0.50$ (-1.84 ppl over uniform). Too narrow a ratio under-exploits layer asymmetry, while too aggressive a ratio ($1.75 \rightarrow 0.25$) starves late-layer refinement.
- **Zero-tuning transfer across architectures and scales**: Across all eight main pairs, tapering wins 8/8 on average commonsense accuracy, 8/8 on LAMBADA perplexity, and 7/8 on WikiText perplexity, with gains persisting at 1.3B—confirming an architecture-agnostic depth principle.

## Highlights & Insights
- **A zero-cost architectural lever**: Tapering requires only changing static per-layer MLP widths with no extra parameters, no extra FLOPs, no routing overhead, and no training-recipe modifications, making it immediately adoptable in production pretraining.
- **End-to-end empirical-to-mechanistic narrative**: The paper moves cleanly from a coarse directional ablation to smooth hardware-aligned schedules, multi-architecture validation, and an independent GPT-2 residual-alignment probe ($\rho_l^{\text{MLP}}$) that directly explains why front-loading works.
- **Broad transferability beyond dense LM MLPs**: The same depth-tapering principle naturally extends to attention head counts, KV dimensions, recurrent state sizes, MoE expert counts per layer, and uniform-depth vision or multimodal backbones (ViT, DiT).

## Limitations & Future Work
- **Single-scale schedule selection**: The authors note that the schedule and width ratio were swept only on the 440M Transformer; transferring $1.50/0.50$ unchanged proves robustness and establishes a lower bound, but optimal ratios may shift with depth, hidden size, token-mixer type, or training budget.
- **Scale ceiling and systems-level trade-offs**: Experiments stop at 1.3B parameters and 100B tokens without evaluating 7B–70B pretraining or post-training (SFT/RL); furthermore, heterogeneous per-layer MLP widths may affect pipeline-parallel load balancing and kernel/graph reuse in distributed training, which is not benchmarked here.
- **Concrete next steps**: Investigate joint tapering across multiple dimensions (e.g., MLP width together with attention heads or MoE expert counts) and characterize scaling laws for the optimal taper ratio as depth and width grow.

## Related Work & Insights
- **vs Layer-wise Scaling (DeLighT, Baroian & Notebomer 2025, Ikeda et al. 2025)**: Prior studies jointly varied multiple axes, compared unequal-cost baselines, or deactivated entire FFNs (altering effective depth), yielding conflicting conclusions (including middle-heavy preferences). TLM keeps every layer active and isolates MLP width at strictly matched cost to establish smooth front-loading cleanly.
- **vs Dynamic Compute Routing (Mixture-of-Depths, MoE, LayerSkip)**: Token-level routing and dynamic early exit introduce routing overhead or load-balancing challenges; TLM is a static depth prior that is orthogonal to token-level sparsity and can be combined with MoE.
- **vs Post-Training Pruning (ShortGPT, SliceGPT, LASER)**: Post-training methods compress redundant late layers only after paying full uniform pretraining cost and typically require recovery fine-tuning, whereas TLM bakes depth-aware capacity allocation directly into pretraining from step zero.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Remarkably simple yet challenges a deeply entrenched uniform-depth default, backed by clean residual-stream geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous equal-budget evaluation across four diverse architectures, three scales, and NIAH long-context retrieval, though lacking 7B+ scale and systems-throughput benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-paced narrative connecting motivating ablations, formal schedules, and mechanistic analysis.
- Value: ⭐⭐⭐⭐⭐ A near-zero-cost architectural default with direct practical value for next-generation language model pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Copy-Paste Language Models](copy-paste_language_models.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[ICLR 2027\] Matryoshka Language Model Suites](matryoshka_language_model_suites.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](../../NeurIPS2026/llm_pretraining/looped_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
