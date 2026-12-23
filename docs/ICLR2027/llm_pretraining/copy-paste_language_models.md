---
title: >-
  [Paper Note] Copy-Paste Language Models
description: >-
  [ICLR 2027][Pretraining][Copy-Paste Mechanism] Adds a lightweight Copy-Paste pointer head alongside the LM head to bypass the low-rank gradient bottleneck, accelerating pretraining and boosting SFT, long-context, and retrieval performance across backbones.
tags:
  - ICLR 2027
  - Pretraining
  - Copy-Paste Mechanism
  - Softmax Bottleneck
  - Long-Context Efficiency
date: 2026-12-19
content_hash: 7099dc5efd0fcc0d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Copy-Paste Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.19247](https://arxiv.org/abs/2610.19247)  
**OpenReview**: [https://openreview.net/forum?id=RsR9OqpcE9](https://openreview.net/forum?id=RsR9OqpcE9)  
**Area**: Pretraining  
**Keywords**: Language Model Pretraining, Copy-Paste Mechanism, Pointer Networks, Softmax Bottleneck, Long-Context Efficiency  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/](https://en.papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/)  

## TL;DR
This paper introduces Copy-Paste Language Models (CPLMs), which pair the standard LM head with a lightweight Copy-Paste pointer head at under 1% parameter and throughput overhead to bypass the low-rank LM head gradient bottleneck, delivering faster pretraining convergence and stronger perplexity, SFT reasoning, and long-context retrieval across 135M–1.7B models and diverse backbones.

## Background & Motivation
Lexical repetition is pervasive in natural language and code—roughly 60% of tokens in a 4k-token FineWeb-Edu context have already appeared earlier in the same sequence. Intuitively, Transformers equipped with self-attention, induction heads, and retrieval heads should copy from context effortlessly, yet standard neural language models struggle to learn this elementary operation because of the output layer. Every next-token prediction passes through a linear LM head whose hidden dimension $D$ is far smaller than the vocabulary size $V$. Beyond the classic forward softmax bottleneck that restricts expressible distributions, this low-rank projection severely compresses $V$-dimensional logit gradients down to $D$ dimensions during back-propagation, discarding over 99% of the gradient norm before it reaches the backbone. Consequently, even when the backbone is expressive enough to implement copying, vanilla Transformers fail on a trivial synthetic repetition task once the vocabulary grows large.

The underlying tension is that copying is obstructed not by the backbone's ability to attend across context, but by the shared, static, low-rank output matrix. Pointer networks were largely abandoned after self-attention arrived, and recent attempts to reintroduce output-side pointers into decoder-only Transformers either bolt them on after pretraining or enforce ungated copying, leaving the pretraining gradient bottleneck untouched and risking errors whenever the target token does not appear in the context.

This paper attacks the bottleneck directly at the output layer during pretraining from scratch by opening a dynamic, context-sized prediction and gradient pathway. **Core idea: augment the standard LM head with a lightweight Copy-Paste (CP) pointer head over past context positions, gated by a virtual `<copy>` token emitted by the LM head and backed by a learnable `<sink>` key that defers back to the LM head when no suitable context token exists, thereby mitigating both forward expressivity and backward gradient bottlenecks while giving local backbones global context access.**

## Method

### Overall Architecture
On top of the final hidden representation $h_t \in \mathbb{R}^D$ of any autoregressive backbone, a CPLM runs the standard LM head and a new Copy-Paste (CP) head in parallel. The LM head produces the vocabulary distribution $p_{\mathrm{LM}}$ while assigning probability to a dummy `<copy>` token that opens the copy pathway; the CP head computes scaled dot-product attention between a query from $h_t$ and cached copy keys from all past positions, marginalizes attention weights over positions sharing the same token into $p_{\mathrm{CP}}$, and uses a learnable `<sink>` key to roll back to the LM head when nothing in context matches. The final next-token distribution is a convex mixture of both heads trained end-to-end with standard next-token cross-entropy alone, requiring no auxiliary loss or copy supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    H["Backbone Final Hidden State h_t"] --> LM["Standard LM Head<br/>Vocab dist p_LM & copy gate"]
    H --> CP["Copy-Paste Pointer Head<br/>Past-position attention & marginalization"]
    LM -->|open gate c_t| MIX["<copy>-<sink> Dual-Gated Mixture<br/>Effective weight λ_t = c_t (1 - s_t)"]
    CP -->|copy dist p_CP & sink prob s_t| MIX
    MIX --> OUT["Mixed Next-Token Dist p(v|x_≤t)<br/>End-to-end cross-entropy loss"]
```

### Key Designs

**1. Copy-Paste Pointer Head: Replacing static vocabulary logits with dynamic context positions**
Because the standard LM head maps through a $V \times D$ matrix, its backward pass destroys most of the logit gradient norm whenever $V \gg D$. The CP head sidesteps this static vocabulary projection by targeting past context positions $\tau \in \{1, \dots, t\}$ instead. Using two lightweight projections $W_Q, W_K \in \mathbb{R}^{D \times D}$ (which can even be shrunk to dimension 64 with virtually no loss), it forms a current query and past copy keys, computes scaled dot-product attention weights $\alpha_t(\tau)$, and sums the mass of positions emitting the same token:

$$p_{\mathrm{CP}}(v \mid x_{\leq t}) = \sum_{\tau \leq t\,:\,x_{\tau}=v} \alpha_t(\tau)$$

This design matters as much for optimization as for forward expressivity. In the backward pass, the effective output matrix of the CP head has shape $t \times D$ rather than $V \times D$. Because typical context lengths are much smaller than the vocabulary, the CP head preserves up to 85% of the gradient norm at early sequence positions compared to less than 1% through the LM head, delivering a far richer training signal to the backbone. For sliding-window or linear-recurrent backbones, caching a single copy key per token also grants direct access to the entire prefix at minimal memory cost.

**2. `<copy>`-`<sink>` Dual-Gated Mixture: Enabling skip-on-demand decoding and safe fallback**
Combining a pointer with a vocabulary softmax via a shared normalizer (as in CopyNet) or ungated partitions (as in Chang et al., 2023) forces copy attention to run at every decoding step and can trap the model inside in-context tokens when the true next token is novel. CPLM splits control into two complementary gates. First, the LM head appends a dummy `<copy>` token that is never a ground-truth label; its softmax probability $c_t$ over $\mathcal{V} \cup \{\texttt{<copy>}\}$ acts as the opening gate, while $p_{\mathrm{LM}}$ remains normalized over $\mathcal{V}$ alone. Second, the CP head appends a learnable `<sink>` key whose attention weight $s_t$ rolls mass back to the LM head when no context position is appropriate. Together they define the effective copy weight and mixed output distribution:

$$p(v \mid x_{\leq t}) = (1 - \lambda_t)\,p_{\mathrm{LM}}(v \mid x_{\leq t}) + \lambda_t\,p_{\mathrm{CP}}(v \mid x_{\leq t}), \qquad \lambda_t = c_t\,(1 - s_t)$$

This two-sided gate offers two concrete advantages. On small-window backbones, the backbone may not know in advance whether a target token exists outside its local window, so `<sink>` provides a safe escape hatch after copying is triggered. At inference time, because $c_t$ is known before computing copy attention, exact sampling can run in two stages—computing copy attention only when `<copy>` is sampled—and greedy decoding can skip copy attention outright whenever the top-two LM head probabilities satisfy $(1 - c_t)(p_1 - p_2) \ge c_t$.

### Loss & Training
CPLMs are trained end-to-end strictly with standard next-token cross-entropy on the mixture distribution $p(v \mid x_{\leq t})$, using identical hyperparameters to vanilla baselines (SmolLM2 recipe with AdamW, WSD learning-rate schedule, bf16 mixed precision, vocabulary size 49,152, and tied embeddings). During training, a fused kernel computes the CP distribution and its loss contribution without materializing a $T \times T$ vocabulary-level matrix. On a single B300 GPU, a 1.7B CPLM trains at 96.9% of vanilla throughput, while 9B and 30B models stay within 1% of vanilla throughput with only 0.5% and 0.2% additional parameters respectively.

## Key Experimental Results

### Main Results
The authors pretrain 135M (20B tokens), 360M (20B tokens), and 1.7B (200B tokens) models from scratch on FineWeb-Edu across full attention (Full), sliding-window attention (SW-256), interleaved hybrid attention (Hybrid 3:1), and 135M Gated DeltaNet (GDN / Hybrid-GDN) backbones. The table below summarizes the 1.7B results across zero-shot base benchmarks (Table 1), Tulu-3 supervised fine-tuning (Table 2), and long-context evaluations (Table 3 and 64k single-needle retrieval):

| Backbone | Variant | Base Zero-Shot Avg (%) | SFT Avg (%) | MATH / GSM8K (%) | LongBench 16k Avg | RULER / BABILong (0–16k) | NIAH 1k–64k Avg (%) |
|----------|---------|------------------------|-------------|------------------|-------------------|--------------------------|---------------------|
| Full | Vanilla | 62.45 | 24.2 | 13.9 / 28.9 | 10.4 | 33.6 / 26.4 | 49.7 |
| Full | CPLM | **63.06** | **26.4** | **17.5 / 33.1** | **12.2** | **39.6 / 32.0** | **54.8** |
| Hybrid 3:1 | Vanilla | 62.22 | 24.3 | 16.5 / 27.9 | 9.5 | 33.2 / 27.7 | 58.2 |
| Hybrid 3:1 | CPLM | **62.59** | **25.5** | **17.4 / 30.4** | **14.3** | **37.8 / 32.9** | **83.6** |
| SW-256 | Vanilla | 61.63 | 18.9 | 7.2 / 18.6 | 7.4 | 7.9 / 13.8 | 14.3 |
| SW-256 | CPLM | **62.48** | **24.0** | **16.4 / 25.2** | **13.4** | **29.2 / 16.1** | **99.4** |

In terms of training dynamics and memory efficiency, 1.7B Full and Hybrid CPLMs reach the final vanilla validation loss $1.25\times$ faster, while SW-256 CPLM converges $2\times$ faster. At 4k context, SW-256 CPLM matches the Full vanilla baseline at $12\times$ less memory per token (copy cache included), and on 16k FinePDFs documents ($4\times$ pretraining length) CPLM perplexity steadily drops to 6.5–7 whereas all vanilla models plateau or diverge past 1k tokens. On the heavily optimized NanoGPT speedrun, CPLM also improves upon the prior record by 11.3%.

### Ablation Study
To isolate whether CPLM gains arise from the specific pointer formulation or from bypassing the LM head gradient bottleneck, the authors evaluate alternative output mechanisms (Table 8), a stop-gradient intervention (Table 15), and bottleneck-free byte-level pretraining (Table 16) at 135M scale:

| Config (135M) | Metric | Result | Note |
|---------------|--------|--------|------|
| Vanilla (Full / SW-256) | FineWeb-Edu Val PPL | 16.34 / 16.88 | Baseline (3-seed std 0.015–0.037) |
| Chang et al. (2023) CPR (Full / SW-256) | FineWeb-Edu Val PPL | 16.33 / 16.62 | Ungated partition; trails all pointer variants |
| Sigmoid Gate / Shared Softmax (Full) | FineWeb-Edu Val PPL | 15.94 / 15.88 | Close to CPLM, but Shared Softmax cannot skip copy attention |
| CPLM w/o sink (Full / SW-256) | FineWeb-Edu Val PPL | 15.87 / 16.10 | Removing sink noticeably hurts small-window SW-256 |
| CPLM w/ sink (Full / SW-256) | FineWeb-Edu Val PPL | **15.85 / 16.02** | Best overall; reaches 13.31 / 13.82 on FinePDFs @2k |
| CPLM + stop-gradient (Full) | Val NLL / PPL | 2.786 / 16.22 | Blocking CP-to-backbone gradients retains only ~25% of gain (-0.008 vs. -0.031 nats) |
| Byte-level Vanilla vs. CPLM ($V=257 < D=576$) | Val NLL (nats/byte) | 0.6908 vs. 0.6918 | With a full-rank LM head, CPLM yields no gain despite active copying ($c_t=0.339$) |

### Key Findings
- **The backward gradient pathway drives most of the gain**: Stopping CP-head gradients into the backbone eliminates roughly 75% of the NLL improvement and causes the model to shut down copying ($c_t$ drops from 0.21 to 0.046). Conversely, when the LM head is full-rank in byte-level modeling ($D > V$), CPLM brings no perplexity benefit even though it copies frequently. This confirms that mitigating the LM head gradient bottleneck is the primary mechanism—and explains why CPLMs also lower NLL on non-copied tokens where $c_t \approx 0$.
- **Tiny copy dimensions and standalone document memory for RAG**: Shrinking CP query/key dimension from $D=576$ down to 64 ($9\times$ smaller cache) keeps 135M SW-256 validation perplexity within 0.02 points. On HotpotQA with up to 500 distractor paragraphs, encoding documents independently and hiding their backbone KV caches so the model reads documents exclusively through CP copy keys retains 90–97% of full-context accuracy at 5 distractors and reaches 34–38% EM at 500 distractors—matching or beating models with full document KV caches at a $50\times$ smaller cache footprint.
- **Fewer backbone induction heads and stronger out-of-distribution transfer**: On random-sequence repetition probes, 1.7B CPLMs copy nearly perfectly while needing only 4 induction heads at $T=128$ versus 13–15 in vanilla models, showing that the CP head offloads copying capacity from the backbone. On unseen non-English FineWeb2 languages, English-pretrained 135M CPLMs reduce perplexity by 14% (Arabic) to 22% (Mandarin Chinese).
- **Sub-quadratic backbones gain the most, but full-attention length failure remains**: SW-256 CPLM jumps from 14.3% to 99.4% on 1k–64k NIAH, and Gated DeltaNet backbones improve by 1–6 PPL on OOD documents. However, Full-attention CPLM still collapses past 16k on RULER and NIAH, indicating that the CP head cannot rescue backbone representations once positional extrapolation breaks down.

## Highlights & Insights
- **Clean two-sided causal interventions pinpoint the mechanism**: Rather than resting on the intuitive claim that copying helps rare words, the authors pair a stop-gradient ablation with a bottleneck-free byte-level control to establish that the CP head primarily works by opening an uncompressed gradient pathway to the backbone.
- **Embedding `<copy>` inside the LM head enables exact two-stage decoding**: Making the copy gate a virtual vocabulary token lets the decoder observe the copy probability bound before touching the copy cache, supporting exact two-stage sampling and guaranteed-exact copy-skipping during greedy decoding.
- **Reusable copy keys offer a compact alternative to precomputed KV-cache RAG**: Demonstrating on HotpotQA that independently encoded single-vector copy keys rival full-layer KV caches at $50\times$ lower memory—and can likely shrink further with 64-dim projections—opens a practical design space for memory-constrained RAG and sub-quadratic architectures.

## Limitations & Future Work
- **Scale ceiling and evolving bottleneck ratio**: Full pretraining experiments stop at 1.7B parameters (9B and 30B are benchmarked only for speed and memory). As hidden dimension $D$ grows relative to vocabulary size $V$ in larger models, the LM head gradient bottleneck weakens, so measuring how CPLM gains scale to 7B–70B+ models remains open.
- **Single-token in-context scope and backbone extrapolation limits**: The CP head only relieves the bottleneck for individual tokens already present in the current context; extending it to multi-token spans or external corpora is left to future work. Moreover, it cannot overcome full-attention positional collapse beyond YaRN's effective window.
- **Verbatim reproduction risks**: Because CPLMs copy from context much more faithfully, they may more readily reproduce sensitive or copyrighted text supplied in prompts, warranting dedicated safety and memorization evaluations before deployment.

## Related Work & Insights
- **vs Pointer-Generator (See et al., 2017) & CopyNet (Gu et al., 2016)**: Both were designed for encoder-decoder copying from a source sequence; CPLM adapts pointer mixtures to decoder-only pretraining at scale. While perplexity across pointer variants is close, the `<copy>`-`<sink>` gate uniquely allows skipping copy attention at inference time and reveals the gradient-bottleneck mechanism behind pretraining gains.
- **vs Chang et al. (2023) pointer partitions**: They address the forward softmax bottleneck by continuing training of pretrained GPT-2/T5 models with ungated output partitions. Pretraining from scratch shows ungated partitions trail all gated pointer variants, and post-hoc adaptation misses the backbone optimization benefits during pretraining.
- **vs Neural Cache (Grave et al., 2017) & precomputed KV-cache RAG (TurboRAG, CacheBlend)**: Adding a tuned inference-time neural cache to 1.7B vanilla models yields virtually zero gain (optimal weight $\gamma \le 0.002$), proving joint training is essential. Compared to caching per-layer KV states for RAG documents, CPLM's standalone copy keys store one vector per token at $50\times$ smaller cache size.

## Rating
- Novelty: ⭐⭐⭐⭐☆ While pointer mechanisms are well known, connecting them to the LM head backward gradient bottleneck and validating them across modern pretraining backbones and standalone copy-key retrieval is a sharp insight.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 135M–1.7B pretraining, four backbone families (Full/SW/Hybrid/GDN), SFT, long-context benchmarks, HotpotQA retrieval, NanoGPT speedrun, and rigorous causal ablations (stop-gradient and byte-level).
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, restrained math, and tightly structured empirical analysis with no filler.
- Value: ⭐⭐⭐⭐⭐ Minimal architectural change with near-zero overhead that speeds up pretraining while dramatically strengthening sliding-window and recurrent backbones—high practical and research value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Tapered Language Models](tapered_language_models.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[ICLR 2027\] Matryoshka Language Model Suites](matryoshka_language_model_suites.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)

</div>

<!-- RELATED:END -->
