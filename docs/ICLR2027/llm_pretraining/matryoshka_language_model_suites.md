---
title: >-
  [Paper Note] Matryoshka Language Model Suites
description: >-
  [ICLR 2027][Pretraining][Nested Language Model Suite] Trains a nested suite of sub-models with increasing width and depth end-to-end, cutting 3B-suite pretraining compute by 36% at near-parity accuracy while boosting speculative decoding throughput by 14-26%.
tags:
  - ICLR 2027
  - Pretraining
  - Nested Language Model Suite
  - Online Knowledge Distillation
  - Speculative Decoding
date: 2026-12-19
content_hash: 34321b3729677735
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/matryoshka_language_model_suites/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/matryoshka_language_model_suites/) for clean math rendering, diagrams, and cross-venue search.

# Matryoshka Language Model Suites

**Conference**: ICLR 2027  
**arXiv**: [2608.09703](https://arxiv.org/abs/2608.09703)  
**Code**: [https://huggingface.co/nthngdy/matryoshka-3B](https://huggingface.co/nthngdy/matryoshka-3B)  
**Area**: Pretraining  
**Keywords**: nested language model suite, joint pretraining, online knowledge distillation, speculative decoding, width-depth scaling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/matryoshka_language_model_suites/](https://en.papernotes.org/ICLR2027/llm_pretraining/matryoshka_language_model_suites/)  

## TL;DR
This paper introduces Matryoshka Language Model Suites, an end-to-end pretraining framework that stacks sub-models of increasing width and depth into a single nested architecture, matching independently trained 500M/1.5B/3B baselines with 36% less training compute while improving speculative decoding throughput by 14–26%.

## Background & Motivation
Because LLM training and serving costs scale steeply with parameter count, model releases routinely ship as multi-size suites spanning orders of magnitude to cover diverse latency and memory budgets. Yet the standard recipe still trains every size in the suite independently from scratch, and improving smaller models via distillation requires either storing massive offline teacher logits or running a separate teacher forward pass alongside student training. At inference time, pairing an independently trained small model and large model for speculative decoding doubles memory pressure for weights and KV cache, and weak cross-model output alignment makes moderately sized drafts (such as a 1:6 ratio of 500M to 3B) slower than plain autoregressive decoding.

Existing attempts to extract multiple model sizes from a single network struggle to satisfy both from-scratch suite pretraining and genuinely lightweight standalone deployment. Early-exit methods such as LayerSkip enforce a single fixed hidden dimension across all exits, preventing smaller sub-models from using width appropriate to their parameter count. Nested Transformers such as MatFormer vary only the FFN intermediate width while sharing the full attention backbone, locking every sub-model to the largest model's KV-cache footprint and imposing a high minimum parameter floor. Conversely, elastic compression approaches like Flextron and Nemotron Elastic operate via continued training on an already-trained checkpoint rather than addressing the cost of pretraining a model suite from scratch.

This paper exploits a structural property common to every model suite: all constituent sizes are trained on the same data distribution and should share computation rather than duplicate it. **Core idea: progressively stack smaller sub-models of increasing width and depth into one nested Transformer using a parameter-free, norm-matched inter-model junction, producing all sub-model logits in a single forward pass for nearly free online distillation while yielding detachable standalone checkpoints and shared-KV-cache speculative decoding.**

## Method

### Overall Architecture
A Matryoshka suite arranges $M$ sub-models of increasing size into a single sequential pipeline: the smallest sub-model processes standard token embeddings through its $n_1$ Transformer layers, and its output representation is norm-rescaled and concatenated with fresh embeddings for the newly added channels to feed the next wider sub-model, repeating up to the largest model. Each sub-model attaches its own LM head at its exit point, so one forward pass through the full network yields logits for all $M$ sizes simultaneously, enabling online distillation from the largest exit to all smaller ones. At deployment, any prefix of $m$ blocks can be detached as an independent checkpoint with its own depth and KV-cache footprint, and any nested pair $(m, m')$ directly serves as a weight- and KV-cache-shared draft-verifier pair for speculative decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Input token sequence"] --> M1["Joint Width-and-Depth Nesting<br/>Sub-model 1 (n1 layers, width D1)"]
    M1 --> H1["Sub-model 1 exit<br/>Dedicated LM Head + CE loss"]
    M1 --> J1["Parameter-Free Norm-Matched Junction<br/>L2 rescaling + concat fresh embeddings"]
    J1 --> M2["Sub-models m+1 ... M<br/>Progressively wider & deeper to width DM"]
    M2 --> HM["Largest sub-model exit<br/>Dedicated LM Head + teacher logits"]
    HM -->|stop_grad teacher dist.| DIST["Zero-Overhead Online Distillation<br/>Supervises all m < M exits"]
    H1 --> DIST
    M1 -.->|Reuse early layers & KV cache| SD["Shared-Weight & KV-Cache Speculative Decoding<br/>Sub-model m draft + sub-model m' verifier"]
    M2 -.-> SD
```

### Key Designs

**1. Joint Width-and-Depth Nesting with Detachable Sub-Models: scaling compute and KV cache together**

Conventional suites maintain $M$ disjoint parameter sets, whereas fixed-width early-exit and FFN-only nested methods fail to reduce attention memory for smaller models. Matryoshka enforces strict parameter nesting across all backbone weights except the LM heads, $\theta_1 \subset \theta_2 \subset \cdots \subset \theta_M = \theta$, where each sub-model $T_{\theta_m}$ has its own width $D_m$ and depth $n_m$ satisfying non-decreasing widths $D_1 \le D_2 \le \cdots \le D_M$.

Because both width and depth grow across exits, each sub-model can be detached as a standalone checkpoint whose parameter count, per-token FLOPs, and KV cache all shrink proportionally. In the 3B suite, total parameters drop from 5.2B (three independent Vanilla models) to 3.2B (-38%), and the 500M exit requires only 96 KB/token of KV cache compared to 280 KB/token for a 3B universal backbone, matching an independently trained 500M checkpoint.

**2. Parameter-Free Norm-Matched Inter-Model Junction: bridging width transitions without training instability**

Passing the output $o_\theta^m(x) \in \mathbb{R}^{D_m}$ of sub-model $m$ into a wider sub-model $m+1$ (width $D_{m+1} \ge D_m$) by naively concatenating a fresh input embedding $e_\theta^{m+1}(x) \in \mathbb{R}^{D_{m+1}-D_m}$ creates a severe magnitude mismatch: deep Transformer activations have much larger norms than input embeddings, destabilizing optimization in the lower channels. Replacing the fresh channels with zeros avoids mismatch but starves the added dimensions of initial token signal.

To solve this without adding any learnable projection parameters, the junction rescales the upstream sub-model output to match the L2 norm of the fresh embedding before concatenation:

$$\tilde{o}_\theta^m(x) = o_\theta^m(x) \cdot \frac{\|e_\theta^{m+1}(x)\|_2}{\|o_\theta^m(x)\|_2}, \qquad o_\theta^{m+1}(x) = T_\theta^{m+1}\!\left(\operatorname{concat}\!\left(e_\theta^{m+1}(x),\;\tilde{o}_\theta^m(x)\right)\right)$$

The first $D_m$ channels carry calibrated semantic features from sub-model $m$, while the remaining $D_{m+1}-D_m$ channels behave like standard token embeddings for incremental capacity. Both components—the fresh embeddings and norm rescaling—prove essential in ablations.

**3. Zero-Overhead Online Distillation: turning the largest sub-model into a free live teacher**

In standard suite pretraining, distilling the largest model into smaller siblings demands either large disk budgets for cached teacher logits or costly parallel teacher forward passes. Because a Matryoshka forward pass through $\theta_M$ already computes logits $l_t^1, \dots, l_t^M$ for every exit at every step, online distillation becomes an almost free by-product.

For each smaller sub-model $m < M$, the method adds a cross-entropy distillation loss against the stop-gradient softmax distribution of the largest sub-model $M$ and combines it convexly with the standard next-token cross-entropy loss:

$$\mathcal{L}_d^{M \to m} = -\sum_{v=1}^{V} \texttt{stop\_grad}\!\left(\sigma(l_t^M)_v\right) \log \sigma(l_t^m)_v, \qquad \mathcal{L}^m = (1 - \alpha_d)\mathcal{L}_{\mathrm{ce}}^m + \alpha_d \mathcal{L}_d^{M \to m}$$

The total training objective sums $\mathcal{L}^m$ over all $M$ sub-models. Since the teacher is still evolving online, the distillation coefficient $\alpha_d$ must be kept lower than in offline distillation ($\alpha_d = 0.3$ works best; overly large values over-weight the evolving teacher and hurt language modeling quality).

**4. Shared-Weight and KV-Cache Speculative Decoding: making large draft ratios practical**

Standard speculative decoding typically restricts draft models to 1–2 orders of magnitude smaller than the verifier, because larger drafts incur separate KV-cache memory and drafting FLOPs that outweigh acceptance gains. In a Matryoshka suite, any pair $(m, m')$ with $m < m'$ forms a nested draft-verifier pair where the verifier's first $n_1 + \cdots + n_m$ layers are identical to the draft model.

During verification, the KV cache populated during drafting is reused directly for all shared layers, and the verifier only executes the remaining $n_{m+1} + \cdots + n_{m'}$ layers. Eliminating the separate draft KV cache raises maximum batch size on an 80GB A100 from 64 (Vanilla) to 102, while shared early weights and online distillation boost draft-verifier agreement—turning a 1:6 pair (500M/3B) from a net slowdown under Vanilla nucleus sampling into a 20–40% speedup over standard autoregressive decoding. This structure is also orthogonal to draft-head accelerators such as EAGLE or MEDUSA.

### Loss & Training
Allocating width and depth across nested blocks is guided by closed-form parameter, KV-cache, and per-token FLOPs equations. For the main 3B suite (exits at 500M / 1.5B / 3B with head dimensions 64 / 96 / 128), sweeping total layer budgets $L \in \{28, 39, 50\}$ shows that $L=28$ forces wide matrices with excessive FLOPs, while $L=50$ inflates KV cache by 25–40%; $L=39$ is the only budget containing a Pareto-equivalent frontier relative to the 28-layer Vanilla 3B baseline (266.0 KB/token KV cache, 5.54 GFLOPs/token). Sweeping valid depth triplets within $L=39$ yields $(n_1, n_2, n_3) = (24, 10, 5)$ with hidden widths $(1024, 2304, 4352)$, matching the Vanilla 500M shape exactly at the first exit.

Both suites are trained from scratch on 35B tokens of FineWeb-Edu (sequence length 2,048, SmolLM2 tokenizer with 49,152 vocabulary, RoPE $\theta_{\mathrm{RoPE}} = 10^5$) using AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$, peak LR $4\times 10^{-4}$, weight decay 0.01, grad clip 1.0), batch size 512 sequences, bf16 precision, and a WSD schedule (33,000 total steps with 3,000 cooldown steps) with $\alpha_d = 0.3$. Training both 3B suites takes 52 NVIDIA B200 GPU-days combined; the Matryoshka suite uses $7.0 \times 10^{21}$ FLOPs, 36% less compute than the 35B-token Vanilla suite (a compute-matched Vanilla baseline is additionally cooled down at 23B tokens).

## Key Experimental Results

### Main Results
Zero-shot accuracy across seven multiple-choice benchmarks (ARC-Easy, ARC-Challenge, HellaSwag, LAMBADA, OpenBookQA, PIQA, Winogrande) and average out-of-distribution byte perplexity across five corpora (WikiText-103, C4, PG-19, arXiv, PubMed Central):

| Size | Method | ARC-E | ARC-C | HS | LAMBADA | OBQA | PIQA | WG | Avg Acc. ↑ | OOD Byte PPL ↓ |
|------|--------|-------|-------|----|---------|------|------|----|------------|----------------|
| 500M | Vanilla (=FLOPs) | 56.9 | 31.2 | 43.2 | 36.5 | 34.4 | 68.8 | 51.5 | 46.1 | 2.295 |
| 500M | Vanilla (=Tokens) | 59.0 | 31.5 | 44.8 | 37.8 | 35.2 | 68.6 | 52.0 | 47.0 | 2.263 |
| 500M | Matryoshka | 58.8 | 30.7 | 44.4 | 36.1 | 33.8 | 69.0 | 53.0 | 46.5 | 2.265 |
| 1.5B | Vanilla (=FLOPs) | 62.2 | 34.6 | 50.3 | 42.6 | 37.6 | 71.8 | 52.7 | 50.3 | 2.171 |
| 1.5B | Vanilla (=Tokens) | 65.8 | 35.7 | 53.5 | 43.9 | 39.4 | 72.1 | 56.7 | 52.4 | 2.139 |
| 1.5B | Matryoshka | 63.3 | 35.8 | 53.3 | 44.7 | 40.2 | 71.9 | 56.4 | 52.2 | 2.121 |
| 3B | Vanilla (=FLOPs) | 63.2 | 35.8 | 53.7 | 44.4 | 37.8 | 72.4 | 56.8 | 52.0 | 2.143 |
| 3B | Vanilla (=Tokens) | 64.4 | 37.3 | 56.9 | 46.3 | 38.2 | 73.8 | 57.8 | 53.5 | 2.097 |
| 3B | Matryoshka | 64.6 | 38.0 | 55.9 | 44.9 | 39.0 | 73.2 | 57.7 | 53.3 | 2.067 |

For speculative decoding on an 80GB A100 (500M draft / 3B verifier, 1,024-token prompts, 512 generated tokens, $T=0.4$), Matryoshka reaches 2,650 tokens/s at draft length 6 in greedy mode versus 2,100 tokens/s for Vanilla (+26%), and achieves a 14% throughput gain with +5% average accepted length under nucleus sampling ($p=0.9$). Compared with MatFormer at the 200M scale (10B tokens), MatFormer keeps KV cache fixed at 31.5 KB/token across all granularities, whereas Matryoshka scales KV cache down to 6.0 KB/token and achieves lower perplexity at 200M (17.92 vs. 19.34 for MatFormer-XL).

### Ablation Study
Ablation of the inter-model junction and online distillation on the 200M proxy suite (50M / 100M / 200M trained on 20B tokens, using 41% less compute than Vanilla):

| Config | 50M PPL ↓ | 100M PPL ↓ | 200M PPL ↓ | Avg PPL ↓ | Note |
|--------|-----------|------------|------------|-----------|------|
| Vanilla suite | 26.07 | 18.87 | 15.21 | 20.05 | three independently trained baselines |
| Zero padding | 26.98 | 18.83 | 16.01 | 20.61 | +0.54 avg gap over ours; degrades all sizes |
| Input embs. + Distil. (no norm) | 26.69 | 18.44 | 15.67 | 20.27 | +0.20 avg gap; largest hit on 50M |
| Input embs. + Norm (no distil.) | 26.62 | 18.57 | 15.46 | 20.22 | +0.15 avg gap; 50M degrades most |
| Input embs. + Norm + Distil. (ours) | 26.16 | 18.43 | 15.62 | 20.07 | within 0.02 avg PPL of Vanilla |

### Key Findings
- **Dominates at matched compute and matches at matched tokens**: At equal training FLOPs, Matryoshka outperforms Vanilla by +0.4, +1.9, and +1.3 average accuracy points at 500M, 1.5B, and 3B. Against the token-matched Vanilla suite (which uses 57% more compute), Matryoshka stays within 0.5 points at every size, keeps validation PPL within $\pm 1.4\%$, and improves OOD byte PPL at 1.5B and 3B (notably -0.13 on arXiv at 3B).
- **Both norm rescaling and online distillation are vital for smaller exits**: Removing norm rescaling degrades 50M PPL by +0.53 and removing distillation degrades it by +0.46, while zero-padded junctions hurt every scale. Sweeping $\alpha_d \in \{0, 0.3, 0.5, 0.7\}$ shows KL divergence drops monotonically with $\alpha_d$, but $\alpha_d \ge 0.5$ harms absolute LM quality; $\alpha_d=0.3$ minimizes the average NLL gap.
- **Shared weights and distillation unlock large-draft speculative decoding**: Matryoshka pairs exhibit lower KL divergence and higher top-1 next-token agreement than Vanilla pairs (+5.7% final agreement on the 1.5B/3B pair). Combined with KV-cache sharing (max batch size 102 vs. 64), the 500M/3B pair delivers 20–40% speedups over standard autoregressive decoding, whereas the Vanilla 500M/3B pair is slower than autoregressive decoding under nucleus sampling.
- **Uniform loss weights leave room on the table**: Appendix G shows that equal sub-model weights $(1/3, 1/3, 1/3)$ over-serve the 100M exit while leaving 200M as the bottleneck; reweighting only the final 1,000 cooldown steps cuts the average positive PPL excess over Vanilla by ~15%.

## Highlights & Insights
- **Parameter-free norm alignment across heterogeneous widths**: Matching the L2 norm of upstream sub-model outputs to newly introduced channel embeddings cleanly resolves activation-vs-embedding scale mismatch without adding projection matrices or normalization parameters.
- **Coupled training and serving dividends from one architectural decision**: Nesting sub-models turns pretraining distillation into a near-zero-cost by-product and eliminates draft-model KV-cache overhead at inference time, unifying three traditionally separate efficiency problems.
- **Deployment-aware Pareto architecture search**: Using closed-form FLOPs and KV-cache equations to pick total layer budget ($L=39$) and depth splits $(24, 10, 5)$ before training provides a reusable blueprint for designing multi-scale dense or MoE suites under strict serving constraints.

## Limitations & Future Work
- **Scale and post-training behavior remain untested**: The largest experiment stops at 3B parameters and 35B pretraining tokens; how nested suites scale to 70B+ models, trillion-token regimes, and post-training stages (instruction tuning, RLHF, reasoning RL) without cross-size interference is still open.
- **Discrete exit sizes and static loss weighting**: Unlike MatFormer's continuous FFN granularity, Matryoshka fixes a discrete set of $M$ sub-model sizes before training, and the main recipe uses static uniform loss weights rather than an adaptive per-size weighting schedule.
- **Further inference and systems co-design**: Combining nested exits with EAGLE/MEDUSA draft heads and developing custom inference/parallelism kernels for depth-varying widths could push serving gains even further.

## Related Work & Insights
- **vs MatFormer**: MatFormer nests only along FFN width on a shared attention backbone, keeping KV cache constant (280 KB/token on a 3B backbone) and imposing a ~1.05B minimum extractable parameter floor; Matryoshka nests both width and depth to produce detachable checkpoints whose KV cache scales down to 96 KB/token at 500M, trading continuous granularity for discrete standalone sizes.
- **vs LayerSkip / Early Exiting**: Early-exit and self-speculative decoding methods share a single hidden width across all exits; Matryoshka assigns tailored widths and dedicated LM heads to each sub-model, avoiding exit ambiguity and improving the accuracy-memory frontier.
- **vs Flextron / LLaMaFlex / Nemotron Elastic**: Elastic compression derives smaller models via continued training on an existing pretrained LLM; Matryoshka targets from-scratch joint pretraining of an entire model suite, making the two approaches complementary.
- **vs Offline Pretraining Distillation (e.g., MiniPLM)**: Offline distillation reduces data requirements at the cost of storing teacher logits or running separate teacher passes; Matryoshka obtains teacher logits inline from the same forward pass with negligible compute overhead.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines width-and-depth nesting with a parameter-free norm-matched junction to jointly solve suite pretraining, online distillation, and shared-cache speculative decoding.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers compute- and token-matched baselines, OOD perplexity, real A100 speculative decoding throughput, MatFormer comparisons, and thorough 200M ablations, though limited to 3B / 35B-token scale.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, well-explained resource trade-offs with ternary plots and closed-form accounting, and strong appendix analyses.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, low-overhead paradigm for labs and organizations that release multi-size LLM families and care about both pretraining compute and serving throughput.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)
- [\[ICLR 2027\] Tapered Language Models](tapered_language_models.md)
- [\[ICLR 2027\] Copy-Paste Language Models](copy-paste_language_models.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)

</div>

<!-- RELATED:END -->
