---
title: >-
  [Paper Note] Nested Sparsity for Scalable Pretraining and Continual Learning
description: >-
  [ICLR 2027][Pretraining][Nested Sparsity] NESTOR hierarchically composes block-level column-routed attention with column-local MoE experts, achieving 1.13-1.29x pretraining compute efficiency over MoEs while reducing forgetting and scaling better to 64k contexts.
tags:
  - ICLR 2027
  - Pretraining
  - Nested Sparsity
  - Mixture of Experts
  - Continual Pretraining
date: 2026-12-19
content_hash: e4ae137967f32907
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/) for clean math rendering, diagrams, and cross-venue search.

# Nested Sparsity for Scalable Pretraining and Continual Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.31818](https://arxiv.org/abs/2610.31818)  
**OpenReview**: [https://openreview.net/forum?id=iSO6eRGxSg](https://openreview.net/forum?id=iSO6eRGxSg)  
**Area**: LLM Pretraining  
**Keywords**: Nested Sparsity, Conditional Computation, Mixture of Experts, Column-Routed Attention, Continual Pretraining  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/](https://en.papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/)  

## TL;DR
This paper introduces NESTOR, a Transformer architecture with nested sparsity that hierarchically composes block-level column-routed attention with column-local MoE experts, delivering 1.13–1.29× pretraining compute efficiency over iso-sparsity MoE Transformers from 100M to 1B active parameters while reducing forgetting during domain adaptation and widening its compute advantage up to 64k context lengths.

## Background & Motivation
Conditional computation is the standard paradigm for scaling modern large language models (LLMs), yet Mixture-of-Experts (MoE) Transformers confine sparsity almost exclusively to the MLP layer. Every token activates only a small subset of expert MLPs, but still passes through the exact same shared attention parameters and attends over the entire context at every layer. As models and context windows grow, the attention operator consumes a substantial fraction of active parameters and quickly dominates compute at long sequence lengths.

Existing attempts to sparsify attention generally split into two disconnected directions. Sparse attention methods—such as sliding windows, clustering, or query-level top-K block selection (e.g., NSA, MoBA)—sparsify only the attention map to approximate full attention at lower cost, while all tokens still share identical attention weights. Conversely, mixtures of attention heads (e.g., SwitchHead, MoH) route tokens to subsets of attention parameters while still attending to the full sequence. Even approaches that sparsify both attention and MLPs typically route them independently at every layer, missing structural synergy and leaving shared attention weights vulnerable to catastrophic forgetting when continually pretrained on new domains.

This paper generalizes the attention operator in the same way MoE generalizes the MLP, and hierarchically nests the two sparsity mechanisms across multi-layer blocks. A block-level column router assigns each token to a small subset of parallel "columns," each owning both its own multi-layer attention operators and its own pool of experts, so a single routing decision simultaneously sparsifies attention weights, attention patterns, and downstream expert candidates. **Core idea: build NESTOR by hierarchically nesting block-level column-routed attention with column-private MoE experts, paired with a depth-increasing active-column schedule and column attention residuals, to jointly improve pretraining compute efficiency, long-context scaling, and resistance to forgetting in continual learning.**

## Method

### Overall Architecture
NESTOR partitions the network into $B$ blocks, each containing $M_\ell$ layers and $C$ parallel columns. At the entrance of each block, a column router assigns every token to $K_c$ active columns once for the entire block. Across all $M_\ell$ layers inside the block, each column applies causal multi-head attention strictly over the subsequence of tokens routed to it, followed by column-private MoE experts blended with a small bank of cross-column shared experts. Active columns maintain separate residual streams whose means are aggregated across layers via attention residuals, and whose per-column deviations are fused at the output head to predict the next token.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input Token Sequence"] --> B["Block-Level Column-Routed Attention<br/>Select K_c columns; causal attention within each column's tokens"]
    B --> C["Nested Column Experts & Shared Expert Gate<br/>Column-local expert routing fused with shared experts"]
    C --> D["Progressive Active-Column Schedule<br/>K_c ramps from 3 to C=8 with depth"]
    D --> E["Column Attention Residual & Output Deviations<br/>Cross-block mean aggregation + per-column deviations at output"]
    E --> F["Next-Token Logits"]
```

### Key Designs

**1. Block-Level Column-Routed Attention: Jointly sparsifying attention weights and attention maps in one decision**

Standard MoEs force all tokens through identical attention projections and quadratic full-sequence attention, inflating long-context FLOPs and coupling gradients across domains. NESTOR replaces the single attention operator with $C$ parameter-separate column attention operators. At the start of each block, a two-layer GELU router (hidden width 128, with input-dependent Gaussian noise during training and deterministic routing at evaluation) selects $K_c$ active columns $C_j$ and normalized gating weights $w_{jc}$ for each token $x_j$. Crucially, each column $c$ gathers only the subsequence of tokens routed to it, $U_c = \{i \in [S] : c \in C_i\}$, and runs standard causal multi-head attention solely within $U_c$ while retaining global sequence positions $j$ for RoPE:

$$a_j = x_j + \sum_{c \in C_j} w_{jc}\,\mathrm{Attn}_c\!\left(x_j,\,(x_i)_{i \in U_c,\, i \le j}\right)$$

Holding this assignment fixed over all $M$ layers in a block turns each column into a depth-$M$ MoE Transformer operating on a content-selected subsequence. Under balanced routing, each column processes roughly $SK_c/C$ tokens; allocating $H/K_c$ heads per column keeps linear projection FLOPs matched to a dense baseline while reducing the quadratic attention cost from $S^2D$ to $\frac{K_c}{C}S^2D$. Unlike fixed sliding windows, a column's receptive field is data-dependent and can attend to relevant tokens anywhere in the sequence.

**2. Nested Column Experts & Shared Expert Gate: Binding MLP sparsity to column structure**

Column-routed attention paired with a flat, globally shared expert bank yields no reliable gain over a standard MoE baseline in ablations. NESTOR therefore equips each column $c$ with its own $E$ SwiGLU experts and dedicated linear router $r_c$, indexing private experts by the pair $(c, e)$. Within each active column, the router selects $K_e$ experts with softmax weights normalized over all $E$ column experts (preserving gradient flow even when $K_e=1$). Alongside these private experts, each layer includes $E_s=8$ shared experts ($K_s=2$ active) whose weights are tied across columns, and a learned two-way softmax gate $(\lambda_j^s, \lambda_j^p)$ balances the shared and private branches:

$$u_{jc}^m = u_{jc}^{m-1/2} + \lambda_j^s \sum_{e \in E_j^s} \alpha_{je}^s\,\mathrm{MLP}_e^s(h'_j) + \lambda_j^p w_{jc} \sum_{e \in E_{jc}} \alpha_{jce}\,\mathrm{MLP}_{c,e}(h'_j)$$

Setting shared expert width to $2D/K_s$ and column expert width to $2D/(K_c K_e)$ keeps every token's active MLP width fixed at $4D$ across all blocks. This hierarchy aligns coarse context/subspace selection (columns) with fine-grained token transformations (column experts): as formalized in the paper's theoretical analysis, sharing a column's attention pattern and value row space across all $E$ experts lowers the effective parameter count to estimate and isolates domain updates from overwriting other columns' value maps.

**3. Progressive Active-Column Schedule: Sparse early blocks transitioning to full global attention**

Keeping $K_c$ uniformly small across depth severely degrades modeling quality (e.g., constant $K_c=2$ jumps to 3.582 loss at 200M) by over-fragmenting token interactions. After comparing ten schedules at equal FLOPs on the 200M scale, the authors fix $C=8$ and ramp $K_c$ monotonically across seven blocks ($K_c = 3, 4, 5, 6, 6, 7, 8$), placing more layers in deeper blocks and making the final block full-sequence attention ($K_c = C$). This progressive globalization mirrors modern LLMs that interleave local and global attention, except that NESTOR's early sparse layers aggregate semantically routed subsequences rather than fixed positional windows.

**4. Column Attention Residual & Output Deviations: Integrating multi-column residual streams cleanly**

Because each token maintains $K_c$ parallel residual streams $u_{jc}^m$ inside a block, naive summation can blur column-specific features. NESTOR replaces standard residual connections with a width-invariant attention residual: each layer forms its input $h_j$ or $h'_j$ via a learned static query $q$ that softmax-attends over unit-RMS-normalized sources—the token embedding, all previous block outputs, and the current block's stream mean $\bar{u}_j$—with logits scaled by $1/\sqrt{D}$ and learned scalar gains $g_i$. At the output head, the residual sources additionally include each active column's deviation from its block mean, $u_{jc}^\ell - \bar{u}_j^\ell$ (with deviation gains initialized to zero), preserving column-specific signals without redundantly summing nearly identical normalized streams.

### Loss & Training
All models are trained purely with next-token cross-entropy loss and zero auxiliary load-balancing loss; both column and expert routers maintain balance via backpropagation-free bias updates ($\gamma = 10^{-3}$). Attention and expert matrices are optimized with Muon (pretraining base LR 0.01, momentum 0.95 with Nesterov updates, 5 Newton–Schulz iterations, spectral scaling $\sqrt{D_{\text{out}}/D_{\text{in}}}$), while embeddings, output head, routers, norms, and attention residual parameters use AdamW (base LR $3\times 10^{-4}$, $\beta=(0.9, 0.95)$). The column router's final layer uses LR scaled by $1/(128\sqrt{M})$ to account for gradients accumulated across $M$ layers. Pretraining runs on DCLM-baseline at context length 4096 for 50 tokens per active parameter; domain adaptation freezes routers and balancing biases (disabling routing noise) while updating all other weights; long-context extension (8k–64k) increases the RoPE base from $10^4$ up to $5\times 10^6$ and trains all parameters.

## Key Experimental Results

### Main Results
Across four active-parameter scales (100M to 1B) on DCLM-baseline at 4k context, NESTOR consistently achieves the lowest held-out loss while using slightly fewer FLOPs (0.979–0.989×) and matching the MoE baseline's stored parameters. Fitted power laws $L(F) = A F^{-\alpha} + L_\infty$ estimate that MoE and dense Transformers require 1.13–1.29× and 3.1–4.1× more compute, respectively, to match NESTOR's loss:

| Scale (Tokens) | Model | Total Params | Held-Out Loss (nats) ↓ | Est. Compute at Equal Loss |
|---|---|---|---|---|
| 100M (5B) | Dense Transformer | 0.14B | 3.578 | 3.1× |
| 100M (5B) | MoE Transformer | 0.37B | 3.386 | 1.17× |
| 100M (5B) | **NESTOR (Ours)** | 0.38B | **3.356** | **1.00×** |
| 200M (10B) | Dense Transformer | 0.23B | 3.293 | 3.2× |
| 200M (10B) | MoE Transformer | 0.79B | 3.108 | 1.13× |
| 200M (10B) | **NESTOR (Ours)** | 0.76B | **3.092** | **1.00×** |
| 500M (25B) | Dense Transformer | 0.55B | 2.953 | 4.1× |
| 500M (25B) | MoE Transformer | 2.41B | 2.793 | 1.29× |
| 500M (25B) | **NESTOR (Ours)** | 2.44B | **2.758** | **1.00×** |
| 1B (50B) | Dense Transformer | 1.10B | 2.743 | 4.1× |
| 1B (50B) | MoE Transformer | 5.49B | 2.592 | 1.22× |
| 1B (50B) | **NESTOR (Ours)** | 5.53B | **2.571** | **1.00×** |

NESTOR also excels in both continual pretraining benchmarks:
- **Domain Adaptation (32k context, 0.5B tokens, averaged over Books, Math, Code, German)**: Without replay, 500M NESTOR matches the target-domain adaptation gain of 500M MoE and 1B Dense (0.732 vs. 0.734 and 0.735 nats) while forgetting less on DCLM (**0.254** vs. 0.261 for MoE, −3%; and 0.316 for 1B Dense, +21%), using only 0.84× the MoE's forward FLOPs. With 25% pretraining replay, NESTOR again achieves the lowest forgetting on every corpus (mean **0.073** vs. 0.076 for MoE and 0.087 for Dense).
- **Long Context Extension (4k → 64k)**: At equal tokens (0.5B), NESTOR preserves its pretraining margin over MoE across all lengths (e.g., 2.607 vs. 2.632 at 1B, 64k). At equal FLOPs, NESTOR's relative FLOPs per token drop to 0.80–0.84× at 64k, allowing more training steps; with fresh documents, its margin over MoE widens to **−0.047, −0.037, −0.061, and −0.058 nats** at 64k across 100M, 200M, 500M, and 1B (and −0.023 to −0.047 nats even when repeating the same 0.5B-token corpus).

### Ablation Study
Controlled ablations at 200M (10B tokens) and 500M (25B tokens) isolate the contribution of each architectural element (Table 4; dual seeds separated by `/`):

| Config (200M / 500M) | Stored Params | Rel. FLOPs | Held-Out Loss (nats) ↓ | Note |
|---|---|---|---|---|
| 200M MoE Baseline ($E=24, K_e=3$) | 787M | 1.00× | 3.108 / 3.113 | Full attention + flat expert bank |
| 200M Finer MoE ($E=48, K_e=6$, half width) | 781M | 1.00× | 3.107 | Smaller experts alone give no gain |
| 200M NESTOR ($C=1$, dual expert banks + gate only) | 787M | 1.00× | 3.116 / 3.113 | Matches MoE without column routing |
| 200M Column-routed attn + shared MoE bank | 843M | 0.98× | 3.097 | Sparse attention without nested experts |
| **200M Full NESTOR (column attn + nested experts)** | 762M | 0.98× | **3.092 / 3.088** | −0.016 to −0.025 nats vs. MoE |
| 500M MoE Baseline | 2.41B | 1.00× | 2.793 | Larger-scale baseline |
| 500M NESTOR ($C=1$) | 2.41B | 1.00× | 2.794 | Confirms expert-bank split alone is neutral |
| **500M Full NESTOR** | 2.44B | 0.98× | **2.758** | −0.035 nats vs. MoE |

### Key Findings
- **Hierarchical nesting itself drives the gain**: Finer-grained experts, splitting into shared/private banks without columns ($C=1$), or pairing column-routed attention with a flat MoE bank all fail to match full NESTOR, proving that coupling column-routed attention with column-local experts is essential.
- **Attention residuals and progressive scheduling matter substantially**: Removing attention residuals degrades loss by 0.073–0.086 nats across all scales (equivalent to 1.5–2× compute), and column attention residuals pull ahead of merged attention residuals at 1B. Every constant-$K_c$ schedule—even full attention ($K_c=8$)—underperforms the depth-increasing ramp.
- **Routing counterfactuals and mutual information reveal role separation**: Shuffling column assignments at test time spikes loss by 0.40–0.74 nats (18–28× the NESTOR–MoE gap), confirming non-trivial content routing. Yet column selection carries almost no corpus identity (0.05 bits) and changes on only 4.7% of tokens during domain adaptation with frozen routers, whereas within-column expert routing captures domain specialization (0.28 bits).
- **Better scaling than sliding-window MoEs**: Iso-attention-FLOP sliding-window MoEs stay competitive at small scales but lose efficiency relative to NESTOR as scale grows, exhibiting higher fitted irreducible losses $L_\infty$ (1.38–1.69 vs. 1.36 for NESTOR) because fixed local windows cannot capture arbitrary-range content dependencies.

## Highlights & Insights
- **Symmetric unification of attention and MLP sparsity as a meta-architecture**: Extending MoE-style conditional computation to attention and nesting the two per block recovers dense and standard MoE Transformers as $C=1$ special cases, while offering a general meta-architecture where each column could house any sequence-to-sequence backbone (e.g., linear attention or state-space models).
- **Tight empirical-to-theoretical loop**: Section 5's analytically tractable hierarchical latent-variable linear model (coarse label $c$ governing attention pattern and read subspace, fine label $e$ governing output map) cleanly reproduces all three empirical phenomena: pretraining sample/compute multipliers, the long-context token multiplier $R(S) = (S_0 + S)/(S_0 + \rho S)$, and reduced forgetting via avoiding shared value-map row-space interference.
- **Reusable engineering tricks**: Feeding zero-initialized per-column deviations into the output attention residual, scaling the block-level column router's last-layer learning rate by $1/(D_{\text{in}}\sqrt{M})$ to match $M$-layer gradient accumulation, and applying auxiliary-loss-free bias balancing across nested router hierarchies are cleanly transferable to other multi-branch architectures.

## Limitations & Future Work
- **Scale and downstream evaluation gap**: The authors acknowledge that experiments top out at 1B active parameters (5.5B total) and evaluate strictly via held-out cross-entropy loss; whether the 1.13–1.29× compute multiplier holds at 10B+ active scale and translates to post-trained downstream benchmarks (math, coding, long-context QA) remains untested.
- **Missing wall-clock and systems profiling**: Compute comparisons rely on analytical FLOPs (including quadratic attention terms) without reporting actual GPU throughput, gather/scatter kernel overhead for variable-length column subsequences, distributed communication costs, or KV-cache management during autoregressive inference.
- **Full causal attention inside each column**: Because each column still computes full causal attention over its tokens, asymptotic long-context savings saturate at the mean active ratio $\rho$ (~0.75–0.81×). Combining NESTOR columns with sparse or linear attention inside each column could compound long-context efficiency further.

## Related Work & Insights
- **vs Sparse Attention (NSA / MoBA / Sliding Window)**: Those methods sparsify only the attention map while sharing identical attention weights across all tokens to approximate full attention cheaply; NESTOR sparsifies both parameters and attention maps in one routing step and outperforms full-attention MoE baselines, making the two approaches orthogonal and composable.
- **vs Mixture of Attention Heads (MoA / SwitchHead / MoH / ModuleFormer)**: Prior routed-attention architectures sparsify attention parameters while still attending to the full sequence and re-routing independently of the MLP at every layer; NESTOR locks routing per multi-layer block and nests MoE experts inside each column, which ablations show is necessary for consistent gains.
- **vs Expert-Choice Sparse Attention (Piekos et al., 2025)**: Expert-choice attention lets each head select a fixed token subset independently at every layer; NESTOR uses token-choice routing once per block to jointly select multi-layer attention operators and their private experts, enforcing hierarchical consistency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly generalizes MoE conditional computation to attention and hierarchically nests both mechanisms into a clean meta-architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 100M–1B scaling laws, four-domain continual adaptation, 4k–64k context extension, and thorough routing ablations, though downstream benchmarks and wall-clock speed are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid and disciplined exposition with complete mathematical specifications and a theory section tightly aligned with empirical findings.
- Value: ⭐⭐⭐⭐⭐ Opens a promising architectural axis beyond MLP-only MoEs, with strong implications for scalable pretraining, long-context modeling, and continual learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ICLR 2026\] ADEPT: Continual Pretraining via Adaptive Expansion and Dynamic Decoupled Tuning](../../ICLR2026/llm_pretraining/adept_continual_pretraining_via_adaptive_expansion_and_dynamic_decoupled_tuning.md)
- [\[ICLR 2027\] Pretraining Latent Information Feedback Transformers with Teacher Supervision](pretraining_latent_information_feedback_transformers_with_teacher_supervision.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)

</div>

<!-- RELATED:END -->
