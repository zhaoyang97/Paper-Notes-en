---
title: >-
  [Paper Note] Pretraining Latent Information Feedback Transformers with Teacher Supervision
description: >-
  [ICLR 2027][Pretraining][Latent Feedback] LIFT turns recurrent deep-to-shallow state propagation into a fully parallel teacher-forced pretraining objective using top-k next-token distributions, outperforming token- and compute-matched Transformers from 135M to 1B parameters.
tags:
  - ICLR 2027
  - Pretraining
  - Latent Feedback
  - Teacher-Forced Pretraining
  - State Tracking
date: 2026-12-19
content_hash: 392294308ffa26c2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/) for clean math rendering, diagrams, and cross-venue search.

# Pretraining Latent Information Feedback Transformers with Teacher Supervision

**Conference**: ICLR 2027  
**arXiv**: [2609.38149](https://arxiv.org/abs/2609.38149)  
**OpenReview**: [https://openreview.net/forum?id=gv7mtzOYrY](https://openreview.net/forum?id=gv7mtzOYrY)  
**Code**: [https://github.com/dortirosh1/LIFT/](https://github.com/dortirosh1/LIFT/)  
**Area**: Pretraining  
**Keywords**: latent information feedback, teacher-forced pretraining, Transformer architecture, state tracking, distributional state propagation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/](https://en.papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/)  

## TL;DR
LIFT (Latent Information Feedback Transformer) converts recurrent deep-to-shallow state learning into a fully parallel teacher-forced prediction problem using top-$k$ next-token distributions from an off-the-shelf pretrained LM, consistently outperforming token-matched and compute-matched Transformers from 135M to 1B parameters across language modeling, reasoning, and procedural tasks.

## Background & Motivation
Standard autoregressive Transformers are strictly feed-forward across layers: information flows upward and across positions via self-attention, but deep-layer representations are never fed back to shallower layers. The sole downward channel across decoding steps is the single sampled token, which carries at most $\log_2|\mathcal{V}|\approx 17$ bits per step for a 100k vocabulary. This narrow bottleneck forces models to recompute intermediate results that emerged too late in prior steps, discards alternative continuations after sampling, and prevents fixed-depth architectures from scaling sequential computation depth with sequence length.

Recent post-training approaches such as Coconut and CODI attempt to widen this channel by propagating continuous hidden states at inference to compress reasoning traces. However, they rely on expensive sequential latent rollouts during training that do not scale to pretraining and struggle to rewire pretrained weights to rich continuous inputs. Meanwhile, recent pretraining feedback methods such as T2MLR and Full-bandwidth Transformer approximate recurrence via parallel Jacobi iterations, introducing an inherent quality–efficiency tradeoff: more refinement passes improve state approximation but inflate per-token FLOPs and activation memory, causing them to trail vanilla Transformers once compute is matched.

This paper takes a different angle: rather than approximating recurrent states through costly sequential rollouts or multi-pass fixed-point iterations during training, it recycles publicly available pretrained LMs as frozen teachers to supply dense states in a single parallel pass. **Core idea: represent cross-step latent states as top-$k$ next-token distributions, pretrain in parallel for the first 90% of tokens with teacher-forced states and state-alignment supervision, then drop the teacher for the final 10% to adapt the model to its own fed-back states.**

## Method

### Overall Architecture
LIFT attaches a lightweight fusion layer at the input of a standard causal Transformer so that every position receives both the current token $x_i$ and the state $\mathbf{s}_i$ carried from the preceding step, and predicts both the next token $x_{i+1}$ and the next state $\mathbf{s}_{i+1}$ from the same output logits. During the first 90% of pretraining (the trunk phase), a frozen external teacher provides reference states in parallel alongside a state-alignment loss; during the final 10% (the adaptation phase), the teacher is removed and the model adapts to its own iteratively refined states; at inference, the model autoregressively feeds back its own predicted states, or runs a single parallel prefill refinement pass over prompts to recover virtually the full sequential gain.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Sequence"] --> B["Top-k Distributional State Representation<br/>truncate logits to top-k and renormalize with temperature τ"]
    B --> C["SwiGLU Token-State Fusion Layer<br/>soft-token projection + residual fusion + prefix state dropout"]
    C --> D["Standard Transformer Backbone<br/>predict next-token logits and next state"]
    D -->|First 90% trunk| E["Teacher-Forced Parallel Pretraining & State Alignment<br/>frozen teacher states + top-k tail KL supervision"]
    D -->|Final 10% & inference| F["Teacher-Free Self-State Adaptation & Inference Feedback<br/>detached self-refinement + autoregressive state feedback"]
    F -.->|autoregressive feedback / 1-pass prefill refinement| B
```

### Key Designs

**1. Top-k Distributional State Representation: propagating multi-path context in a shared vocabulary space**

Many latent-reasoning methods feed back top-layer hidden vectors, but hidden representations lack shared coordinates across distinct models, making it difficult for a student to regress onto an external teacher's internal activations. LIFT instead constructs the latent state directly from output logits: at each position, only the $k$ largest logits are retained (setting the rest to $-\infty$) and renormalized with temperature $\tau$ into a sparse probability vector $\mathbf{s}_{i+1}\in\mathbb{R}^{|\mathcal{V}|}$:

$$\mathbf{s}_{i+1}=\operatorname{softmax}\big(\operatorname{top}_{k}(\mathbf{o}_{i})/\tau\big)$$

For any teacher and student sharing a tokenizer, these distributions inhabit the exact same coordinate space where every entry corresponds to a token probability. Compared to a single discrete token, the top-$k$ state (default $k=1024,\ \tau=1.5$) preserves ranked alternative continuations and rich contextual cues, allowing the student to seamlessly substitute its own output distributions at inference without cross-space alignment.

**2. SwiGLU Token-State Fusion Layer: low-overhead feedback integration with parallel prefill compatibility**

To combine the sparse state $\mathbf{s}_i$ with the current token embedding $\mathbf{h}_i^0$, LIFT first projects $\mathbf{s}_i$ through the token embedding matrix $E$ to obtain a probability-weighted soft token $E^\top\mathbf{s}_i$. After linear projection $W_s$ and RMSNorm, it is concatenated with the RMSNorm-normalized token embedding into $\mathbf{u}_i$ and fused via a residual SwiGLU block:

$$\hat{\mathbf{h}}^{0}_{i}=\mathbf{h}_{i}^{0}+W_{d}\big(\operatorname{SiLU}(W_{g}\mathbf{u}_{i})\odot W_{u}\mathbf{u}_{i}\big)$$

At position 1, where no prior output exists, a learned initial vector replaces the projected state. This fusion layer accounts for all added parameters—only $11d^2$ weights plus the initial vector, or 3% of the 1B model, shrinking with depth as $11/(16L)$ (roughly 0.85% at 32B). To preserve parallel prompt prefilling at inference, LIFT applies **prefix state dropout** with probability $p=0.5$ during training: a random prefix length $m$ is sampled per sequence and its states are replaced by a learned bias vector $\mathbf{b}$, training the model to operate cleanly both with and without states.

**3. Teacher-Forced Parallel Pretraining & State Alignment: preserving parallelism while curbing state drift**

While autoregressive decoding is inherently sequential, feeding back the model's own states during pretraining would break sequence-level parallelism. LIFT resolves this by running a frozen off-the-shelf pretrained LM in parallel over each training sequence to precompute teacher states $\mathbf{s}^\star_{i+1}$ (quantized to 8 bits), pairing them with input tokens and forwarding them through the student in a single parallel pass with no gradients flowing into the teacher.

Because the student consumes teacher states during training but its own states at inference, exposure bias could accumulate over long generations. LIFT mitigates this by adding a state-alignment loss $\lambda\mathcal{D}_k(\mathbf{o}_i^\star\|\mathbf{o}_i)$ ($\lambda=1.5$) to standard next-token cross-entropy. Specifically, $\mathcal{D}_k$ computes the temperature-scaled forward KL over the teacher's top-$k$ support $S$ while collapsing all remaining probability mass ($1-P$ vs. $1-Q$) into a single tail outcome:

$$\mathcal{D}_{k}(\mathbf{o}^{\star}_{i}\,\|\,\mathbf{o}_{i})=\tau^{2}\Big[\sum_{v\in S}P\,s^{\star}_{i+1}(v)\log\frac{P\,s^{\star}_{i+1}(v)}{p_{\tau}(v)}+(1-P)\log\frac{1-P}{1-Q}\Big]$$

Including the aggregated tail ensures the loss is minimized precisely when the student matches the teacher on $S$ and places matching mass $1-P$ outside $S$, preventing the distribution over-sharpening that truncated KL would otherwise induce.

**4. Teacher-Free Self-State Adaptation & Inference Feedback: closing the train–inference distribution gap**

Over the final 10% of pretraining (aligned with learning-rate annealing), LIFT drops both the teacher and the alignment term ($\lambda=0$) to adapt the model to its own generated states. Each microbatch samples $R\in\{2,3\}$ passes with equal probability: pass 1 runs without gradients using bias $\mathbf{b}$ everywhere to produce initial self-states; if $R=3$, pass 2 runs without gradients using pass 1's states to refine them; the final gradient-carrying pass consumes the detached states from the prior pass (with prefix state dropout) under the pure language modeling loss. This adds only 1.5 no-gradient forward passes per step on average and requires no extra activation memory.

At inference, each generated token feeds its top-$k$ distribution into the next step. For prompt KV-cache construction, rather than stepping sequentially across $n$ prompt tokens, LIFT can run just 1 parallel refinement pass (one stateless pass followed by one pass fed with its predicted states), recovering 93%–104% of sequential prefill's gain at only $2\times$ prefill FLOPs.

### Loss & Training
During the 90% trunk phase, LIFT optimizes $\mathcal{L}=\sum_i \big(-\log\mathbf{p}_i(x_{i+1})+\lambda\mathcal{D}_k(\mathbf{o}_i^\star\|\mathbf{o}_i)\big)$ with $k=1024$, $\tau=1.5$, $\lambda=1.5$, and prefix state dropout $p=0.5$. Main pretraining runs use the OLMo 2 architecture and corpus at 135M (13.4B tokens), 350M (34.9B tokens), and 1B (107.4B tokens)—each $5\times$ Chinchilla budget—with a WSD schedule (constant peak for 90%, inverse-proportional anneal to $0.1\times$ peak over the last 10% during self-state adaptation). Default teachers are same-size vanilla models pretrained for $10\times$ Chinchilla tokens. Excluding the teacher forward pass, LIFT adds under 9.6% total training FLOPs at 1B and only 4.5% per-token inference FLOPs.

## Key Experimental Results

### Main Results
The table below compares LIFT against non-feedback baselines on the OLMo 2 suite across three scales ($5\times$ Chinchilla budget). The compute-matched Transformer receives LIFT's full training FLOPs—including teacher forward passes, fusion layer, and adaptation passes—translating to 42%–44% more training tokens (19.3B / 49.9B / 152.4B). Metrics cover C4 validation perplexity (PPL), synthetic multi-operand arithmetic BPB, and the three non-floor OLMES benchmark groups (MC accuracy, Gen. F1/EM, and RC BPB).

| Scale | Model | Tokens | C4 PPL ↓ | Arith. BPB ↓ | MC Acc (%) ↑ | Gen. F1/EM (%) ↑ | RC BPB ↓ |
|-------|-------|--------|----------|--------------|--------------|------------------|----------|
| 135M | **LIFT** | 13.4B | **30.65** | **2.29** | 39.4 | **15.5** | **1.078** |
| 135M | LIFT w/o states | 13.4B | 32.44 | 2.42 | 38.7 | 12.0 | 1.105 |
| 135M | Transformer (token-match) | 13.4B | 32.43 | 2.46 | 38.1 | 13.6 | 1.110 |
| 135M | Transformer (compute-match) | 19.3B | 31.04 | 2.50 | **39.5** | 14.1 | 1.080 |
| 135M | Distillation | 13.4B | 31.77 | 2.36 | 39.1 | 12.6 | 1.089 |
| 350M | **LIFT** | 34.9B | **23.82** | **2.12** | **45.0** | **23.2** | **0.921** |
| 350M | LIFT w/o states | 34.9B | 24.96 | 2.21 | 44.2 | 21.0 | 0.945 |
| 350M | Transformer (token-match) | 34.9B | 25.15 | 2.46 | 43.2 | 21.0 | 0.956 |
| 350M | Transformer (compute-match) | 49.9B | 24.32 | 2.33 | 44.1 | 22.0 | 0.942 |
| 350M | Distillation | 34.9B | 24.52 | 2.23 | 44.5 | 22.1 | 0.932 |
| 1B | **LIFT** | 107.4B | **18.81** | 1.99 | **52.5** | **35.0** | **0.772** |
| 1B | LIFT w/o states | 107.4B | 19.62 | 2.05 | 51.2 | 32.9 | 0.791 |
| 1B | Transformer (token-match) | 107.4B | 19.79 | 2.03 | 50.5 | 32.9 | 0.808 |
| 1B | Transformer (compute-match) | 152.4B | 19.17 | 2.07 | 51.6 | 34.8 | 0.792 |
| 1B | Distillation | 107.4B | 19.40 | **1.95** | 52.0 | 34.8 | 0.781 |

On the SmolLM2-135M backbone trained on FineWeb-Edu (10B tokens / $2.3\times 10^{19}$ FLOPs, 3-seed means), LIFT (trained without the KL term here to isolate state propagation) is benchmarked against Jacobi-iteration feedback baselines T2MLR and Multi-pass Transformer:

| Budget | Model | FLOPs / Tokens | PPL ↓ | Arith. BPB ↓ | MC Acc (%) ↑ | Gen. (%) ↑ | RC BPB ↓ | Peak Mem (BS=8) |
|--------|-------|----------------|-------|--------------|--------------|------------|----------|-----------------|
| Token-matched (10B) | **LIFT** | $1.44\times 10^{19}$ | **19.42** | **2.18** | **36.7** | **7.8** | **1.705** | **35.4 GB** |
| Token-matched (10B) | Transformer | $1.02\times 10^{19}$ | 20.30 | 2.35 | 36.2 | 6.7 | 1.761 | — |
| Token-matched (10B) | T2MLR (ours) | $2.32\times 10^{19}$ | 19.92 | 2.27 | 36.5 | **7.8** | 1.737 | 44.7 GB |
| Token-matched (10B) | T2MLR (HF) | $2.35\times 10^{19}$ | 21.55 | 2.38 | 35.3 | 6.5 | 1.816 | — |
| Token-matched (10B) | Multi-pass Transformer | $1.31\times 10^{19}$ | 20.40 | 2.25 | 36.3 | 6.5 | 1.773 | 62.9 GB |
| Compute-matched ($2.3\times 10^{19}$) | **LIFT** | 16.2B tokens | 18.04 | **2.18** | 38.0 | **9.5** | 1.629 | **35.4 GB** |
| Compute-matched ($2.3\times 10^{19}$) | Transformer | 23.0B tokens | **18.02** | 2.30 | **38.1** | 8.5 | **1.622** | — |
| Compute-matched ($2.3\times 10^{19}$) | T2MLR (ours) | 10.0B tokens | 19.92 | 2.27 | 36.5 | 7.8 | 1.737 | 44.7 GB |
| Compute-matched ($2.3\times 10^{19}$) | Multi-pass Transformer | 17.8B tokens | 18.58 | 2.25 | 37.6 | 7.7 | 1.675 | 62.9 GB |

On the controlled $S_5$ permutation composition state-tracking benchmark (2-layer 22M models trained on lengths $N\in[1,16]$), a vanilla Transformer fails from $N\ge 12$ even with $8\times$ or $40\times$ more training steps (3% at $N=12$). Trained in parallel with that failing Transformer$\times 8$ as its teacher, LIFT achieves 100% accuracy at $N=12$ and 50% at $N=16$; when paired with a LIFT-RNN teacher, parallel LIFT extrapolates far beyond training lengths, reaching 96% at $N=32$ and 65% at $N=64$.

### Ablation Study
The table summarizes key ablations at 135M and 1B covering teacher roles, channel width $k$, trunk vs. adaptation phases, and parallel prefill refinement:

| Ablation Axis | Config | Key Metric (C4 PPL ↓) | Note |
|---------------|--------|-----------------------|------|
| Teacher role (135M, 3 seeds) | Full LIFT (input + alignment target) | **30.57 ± 0.08** | Beats compute-matched Transformer (31.04) by 0.47 ± 0.08 |
| Teacher role (135M, 3 seeds) | No teacher (1 Jacobi self-pass) | 31.03 ± 0.05 | Ties compute-matched Transformer; teacher drives 98% of net gain |
| Teacher role (135M, 3 seeds) | Input only ($\lambda=0$, no alignment) | 31.23 ± 0.03 | Trails compute-matched by 0.19; self-state drift costs 0.51 PPL |
| Teacher role (135M, 3 seeds) | Target only (Distillation) | 31.81 ± 0.04 | Trails compute-matched by 0.77; extra compute better spent on data |
| Channel width $k$ (135M) | $k=1$ / $16$ / $128$ / $1024$ / $2048$ | 32.20 / 31.43 / 30.90 / 30.65 / **30.52** | Beats compute-matched only for $k\ge 128$; state gain saturates at $k=1024$ |
| Training phase (1B) | Full LIFT / No adaptation / Adapt-only (10%) | **18.81** / 19.07 / 19.68 | No adaptation keeps 73% of gain; adapt-only gets just 12% (vs. 19.79) |
| Parallel prefill (1B) | 0 refine / 1 refine / Sequential prefill | MC 51.6% / **52.5%** / 52.5% | 1 refinement (2 parallel passes) recovers 93%–104% of sequential gain |

### Key Findings
- **Gains stem from the synergy of the feedback channel and alignment, not distillation alone**: Turning off states at inference (`LIFT w/o states`) drops performance back near the token-matched Transformer, while pure forward-KL distillation trails the compute-matched Transformer at every scale. Only using teacher states simultaneously as inputs and alignment targets beats spending the extra FLOPs on more tokens.
- **Channel width is essential, with the largest gains on procedural tasks**: Narrowing states to $k=1$ retains only 13% of LIFT's perplexity gain and erases arithmetic improvements. At $k=1024$, procedural tasks—multi-operand arithmetic and OLMES pattern continuation (72.1% vs. 66.1% at 1B)—show the sharpest gains, matching or surpassing a vanilla Transformer trained on $2\times$ more tokens at every scale.
- **Token efficiency grows with training and is insensitive to teacher strength**: The token multiplier a vanilla Transformer needs to match LIFT's validation loss widens steadily over training. Moreover, at 1B, swapping the 1B@222B teacher for 1B@4001B or 7B@701B barely moves C4 PPL (18.81 vs. 18.77 vs. 18.85), showing that a modest same-size teacher suffices.
- **Jacobi-iteration baselines lose out once compute is matched**: T2MLR (16 forward passes) improves perplexity at matched tokens but consumes too many FLOPs per token to keep pace at matched compute (10B vs. 23B tokens for vanilla). LIFT avoids multi-pass backprop activation storage—using 35.4 GB peak memory vs. 44.7 GB for T2MLR and 62.9 GB for Multi-pass—while staying ahead or tied on compute-matched accuracy.

## Highlights & Insights
- **Vocabulary distributions as a model-agnostic latent state space**: Using top-$k$ next-token probabilities sidesteps hidden-state coordinate mismatch between teacher and student, enabling plug-and-play teacher forcing during training and zero-adapter self-feedback at inference at a negligible 0.13% FLOPs cost for $E^\top\mathbf{s}_i$ at 1B.
- **Weak-to-strong expressivity leap on $S_5$ state tracking**: Even when supervised by a same-depth Transformer teacher that scores 3% at length 12, a 2-layer LIFT solves length 12 with 100% accuracy. Because the teacher still encodes useful partial-prefix states on shorter spans, LIFT composes them recurrently through its feedback channel to break past the fixed-depth $\mathsf{TC}^0$ ceiling.
- **Practical parallel prefill via prefix state dropout and 1-pass refinement**: Recurrent feedback typically breaks parallel prompt prefilling, but combining prefix state dropout with a single parallel refinement pass restores 93%–104% of sequential prefill quality—adding just 0.5% extra forward passes on long chain-of-thought generations like BBH (209 tokens).
- **Transferable two-stage pretraining recipe**: Decoupling recurrent state supervision into a frozen-teacher parallel trunk followed by a brief detached self-adaptation phase can transfer directly to recurrent memory models, streaming multimodal state propagation, and pretrained latent-thought architectures without incurring sequential BPTT costs.

## Limitations & Future Work
- **Shared-tokenizer teacher requirement and teacher forward overhead**: The current setup assumes a teacher sharing the student's tokenizer (and uses same-architecture teachers in main runs). Training a frontier model far beyond any existing teacher's budget remains untested, and the trunk still pays one teacher forward pass per token (note that the authors also disclose an implementation bug that ran an unused teacher pass during the 10% adaptation phase, slightly favoring compute-matched baselines by ~2.5%).
- **Unverified scaling beyond 1B parameters**: Pretraining experiments stop at 1B parameters and 107B tokens, where complex generative reasoning benchmarks (GSM8K, MATH, HumanEval, MBPP) remain below 3% for all models; verifying LIFT's scaling behavior at 7B–70B+ scales is an important next step.
- **Depth extrapolation bounded by non-recurrent teachers**: On $S_5$, a fixed-depth Transformer teacher yields large gains within the training range ($N=12$) but does not confer unbounded length extrapolation like an RNN teacher ($N=64$). Iterative bootstrapping—using a trained LIFT model as the teacher for the next generation—is a promising path forward.

## Related Work & Insights
- **vs T2MLR / Full-bandwidth Transformer / PonderLM-2**: All pretrain deep-to-shallow feedback, but rely on multi-pass Jacobi iterations over the student's own states, incurring heavy FLOPs and activation memory that hurt compute-matched performance. LIFT eliminates iterative approximation via an external teacher, achieving lower peak memory and stronger compute-matched results at the cost of requiring a pretrained teacher.
- **vs Coconut / CODI / Soft Thinking**: These methods introduce continuous latent thoughts or soft tokens during post-training or training-free inference, often relying on sequential rollouts or replacing discrete tokens. LIFT integrates distributional feedback from the start of pretraining while keeping discrete tokens intact, improving both general language modeling and procedural reasoning.
- **vs Standard Knowledge Distillation**: Distillation uses the teacher solely as an output target while leaving the inference architecture feed-forward. LIFT uses teacher distributions as both input states and alignment targets before transitioning to self-feedback, and ablations show distillation alone underperforms compute-matched standard pretraining.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing recurrent latent feedback as teacher-forced top-$k$ distributional prediction cleanly bypasses both sequential BPTT and the Jacobi quality–efficiency bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines controlled $S_5$ expressivity tests, 135M–1B $5\times$-Chinchilla pretraining, compute- and memory-matched feedback comparisons, and thorough ablations on channel width, teacher strength, and prefill modes.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, transparent mathematical and systems accounting (tail KL, FLOPs breakdown, seed variance, and even candid disclosure of a minor training-script overhead).
- Value: ⭐⭐⭐⭐☆ Offers a practical, low-overhead blueprint for adding deep-to-shallow feedback to standard Transformer pretraining; validating 7B+ scaling and self-bootstrapping teachers will determine its full impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)

</div>

<!-- RELATED:END -->
