---
title: >-
  [Paper Note] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models
description: >-
  [ICLR 2027][LLM (Other)][Continuous Diffusion Language Models] Position-dependent local clocks enable semi-autoregressive continuous diffusion with KV caching and Cache Grab acceleration, reaching 19.5 PPL on OpenWebText and 67.6% pass@1 on GSM8K in 35.5 NFEs.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Continuous Diffusion Language Models
  - Semi-Autoregressive Generation
  - KV Cache
  - Self-Speculative Decoding
date: 2026-12-19
content_hash: 92166245781edfa4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/) for clean math rendering, diagrams, and cross-venue search.

# Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.00894](https://arxiv.org/abs/2610.00894)  
**OpenReview**: [https://openreview.net/forum?id=6mobCb4hQ7](https://openreview.net/forum?id=6mobCb4hQ7)  
**Area**: LLM (Other)  
**Keywords**: continuous diffusion language models, semi-autoregressive generation, position-dependent noise schedules, KV cache, self-speculative decoding  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/](https://en.papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/)  

## TL;DR
Clock Diffusion introduces position-dependent local clocks to turn continuous Gaussian diffusion language models into semi-autoregressive generators (ClockDLMs) with arbitrary-length decoding, KV caching, and Cache Grab accelerated samplers, achieving a 19.5 variational perplexity on OpenWebText (beating block discrete diffusion BD3LM) and 67.6% zero-shot pass@1 on GSM8K in 35.5 NFEs with self-speculative decoding.

## Background & Motivation
Adapting diffusion models to discrete text has long split into two camps: discrete diffusion operating directly over token states (such as SEDD, MDLM, and BD3LM), and continuous diffusion applying Gaussian corruption in an embedding space (such as Diffusion-LM, Plaid, and RePlaid). While recent continuous models like RePlaid, LangFlow, and FLM have closed the gap with full-sequence discrete diffusion on likelihood, they remain impractical for general language modeling. Because every position denoises jointly across a fixed canvas, full-sequence continuous models cannot generate variable-length outputs or reuse a Transformer KV cache, and they still trail autoregressive (AR) models and semi-autoregressive (SAR) discrete diffusion on both perplexity and downstream reasoning benchmarks.

The underlying obstacle is that a single global noise time keeps early tokens in flux until the entire sequence finishes denoising, preventing their key-value states from ever being frozen. Even a block-wise SAR extension along the lines of BD3LM forces the sampler to wait for an entire block to finish in lockstep before writing to the cache. Meanwhile, position-dependent noise schedules such as Rolling Diffusion and Diffusion Forcing have been studied for continuous modalities like video, but they do not provide a complete variational likelihood bound for discrete text, nor do they offer vectorized Transformer training or KV-cache-friendly inference algorithms.

Clock Diffusion addresses this gap by assigning each token position a phase-shifted local clock that decouples its noise progress from global diffusion time, partitioning the sequence at every step into completed, actively denoising ("awake"), and inactive ("snoozed") tokens. **Core idea: formulate sliding-window semi-autoregressive continuous diffusion via position-dependent local clocks so clean prefixes obey pure token-causal attention and support incremental KV caching, then pair it with Cache Grab samplers (confidence-based early committing and progress-preserving self-speculative decoding) to surpass prior diffusion likelihood bounds while sharply reducing inference NFEs.**

## Method

### Overall Architecture
Clock Diffusion applies Gaussian corruption over learned token embeddings while routing each token through a position-specific local clock. The framework connects four components end to end: position-dependent local clocks that instantiate either block or sliding-window SAR diffusion, a vectorized $2L$-length training scheme with causal clean-prefix masking and an unbiased rolling validation estimator, a fused caching-and-denoising inference step that updates the KV cache without extra forward passes, and Cache Grab samplers that commit confident or AR-verified prefixes early while preserving the continuous denoising progress of remaining tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt / Sequence"] --> B["Position-Dependent Local Clocks<br/>Phase offsets split completed, awake, and snoozed sets"]
    B --> C["Vectorized 2L Training & Validation<br/>Causal clean prefix + sorted random window times"]
    C --> D["Fused KV-Cache SAR Sampling<br/>Single forward writes new cache entries and denoises window"]
    D --> E["Cache Grab Accelerated Samplers<br/>Confidence early-commit or progress-preserving SSD"]
    E -->|Unfinished tokens remain| D
    E -->|EOS reached or max length| F["Variable-Length Text Output"]
```

### Key Designs

**1. Position-Dependent Local Clocks & Sliding-Window Parameterization: decoupling token noise levels via phase offsets**

To break the rigid lockstep of full-sequence continuous diffusion, each position $\ell \in \{1,\dots,L\}$ maps global diffusion time $t \in [0,1]$ through a non-decreasing local clock $u^\ell(t) := \operatorname{clip}_{[0,1]}(rt - \varphi(\ell))$, where $\varphi(\ell) \ge 0$ is a per-position "head start" phase and $r := \max_{\ell'} \varphi(\ell') + 1$ rescales global time. For any reverse transition $t \to s$, positions whose local clock decreases form the awake set $\mathcal{A}_{s|t} = \{\ell \mid u^\ell(s) < u^\ell(t)\}$, while positions whose local clock stays constant form the snoozed set $\mathcal{Z}_{s|t}$. By defining the forward kernel for stationary clocks as the Dirac delta $\delta(\mathbf{z}_t^\ell - \mathbf{z}_s^\ell)$, the true reverse posterior on snoozed positions is also a Dirac delta and drops out of the variational KL divergence exactly—so the network only models denoising on awake positions conditioned on already completed tokens $\mathcal{C}_t$.

Different phase functions recover full-sequence diffusion ($\varphi(\ell)=0$), block continuous diffusion (B-ClockDLM), and the paper's flagship sliding-window formulation (ClockDLM). Setting $\varphi_{\text{SW}}(\ell) = (L-\ell)/S$ yields the sliding-window local clock:

$$u_{\text{SW}}^\ell(t) := \operatorname{clip}_{[0,1]}\!\left(\frac{(L+S-1)t + \ell - L}{S}\right)$$

Under this schedule, at most $S$ positions are awake simultaneously, adjacent tokens sit at staggered noise levels, and the phase gap $G_\varphi(\ell, \ell') = (\ell - \ell')/S$ induces a strict left-to-right ordering. Consequently, attention among clean tokens simplifies from block-causal to pure token-causal attention, allowing the sampler to commit and cache any leftmost prefix of the active window without waiting for trailing tokens to finish denoising.

**2. Vectorized $2L$ Training & Unbiased Rolling Validation: parallelizing variable-prefix supervision and exact likelihood bounds**

Because each denoising step conditions on a different clean prefix, naive training cannot evaluate all positions in one forward pass. Following block discrete diffusion, Clock Diffusion concatenates $L$ clean embeddings with $L$ noisy embeddings into a $2L$ canvas and partitions the noisy half into disjoint width-$S$ windows. The $2L \times 2L$ attention mask splits into four quadrants: clean-to-clean is strictly token-causal (or block-causal for B-ClockDLM), clean tokens never attend to noisy tokens, each noisy window attends to clean tokens strictly preceding that window, and noisy tokens attend bidirectionally only within their own window.

Sliding-window training introduces two key adaptations over block training. First, instead of spacing local times rigidly by $1/S$ inside each window, the authors sample $L$ independent times $t^\ell \sim \mathcal{U}[0,1]$ and sort them in ascending order within each width-$S$ group; this preserves the left-cleaner-than-right monotonicity while exposing the denoiser to the irregular inter-token time gaps created by Cache Grab early committing at inference. Second, the exact sliding-window reconstruction loss requires each token at local time zero to condition on $S-1$ trailing tokens at staggered times $j/S$, which would cost $L$ forward passes if evaluated directly. During training, the authors substitute a cheap clean-endpoint proxy ($u^\ell = 0$ everywhere); during validation, they draw a uniform window offset $\rho \in \{0,\dots,S-1\}$, corrupt each group at exact staggered times $u^\ell = j(\ell)/S$, and scale the group-head cross-entropy by $S$, yielding an unbiased Monte Carlo estimator of the exact $L$-term variational reconstruction bound.

**3. Fused KV-Cache SAR Sampling: eliminating extra cache-write forward passes**

With a per-position denoising budget of $N$ steps, standard sliding-window decoding executes $T = (L+S-1)N/S$ denoiser steps (committing one leftmost token per step when $N=S$, or advancing cohorts of $S/N$ tokens together when $N < S$). Because completed tokens in $\mathcal{C}_t$ never change once committed, their keys and values are written to the KV cache once and reused for the rest of generation.

Running a separate clean-token forward pass solely to populate the KV cache would double the number of function evaluations (NFEs) for sliding-window models that commit one token per iteration. Clock Diffusion fuses cache insertion with the next denoising pass by concatenating the newly committed clean tokens $\mathbf{x}^{\mathcal{C}_{s|t}}$ with the incoming active noisy latents $\mathbf{z}_s^{\mathcal{A}_{s|t}}$ and applying a custom attention mask. Under this mask, newly committed tokens attend causally to the existing KV cache and to each other while remaining masked from all noisy tokens—producing the exact same cached KV entries as a standalone forward while letting active noisy tokens immediately condition on the newly committed prefix.

**4. Cache Grab Accelerated Samplers (Confidence & Self-Speculative Decoding): early prefix committing with preserved denoising progress**

Standard clock sampling waits until every token exhausts its full $N$-step budget, even when many tokens become highly predictable much earlier. Exploiting the causal clean-prefix mask of ClockDLMs, the paper introduces two Cache Grab samplers that pull extra tokens from the left side of the active window into the KV cache:

**Cache Grab-Confidence** is training-free. After each denoising step, any position in the active window is marked eligible if its clock has reached zero ($k^\ell = N$) or if its top-1 softmax probability meets a threshold $\eta$. The sampler commits the longest contiguous eligible prefix starting from the leftmost slot, writes those tokens to the KV cache, shifts the remaining active positions left while keeping their continuous latents and accumulated ages intact, and refills the right side from the Gaussian prior.

**Cache Grab-SSD** leverages the fact that the sliding-window $2L$ training mask is identical to hybrid AR + diffusion training masks. By adding an AR language modeling loss (weight 1.0, tied output head) on the clean half during training, one model serves as both diffusion drafter and AR verifier. Each inference iteration runs one diffusion forward to draft the active window and one causal AR forward to verify it, committing the longest matching prefix plus the AR correction at the first disagreement (guaranteeing $1$ to $|\mathcal{A}|$ committed tokens per iteration while matching exact AR greedy outputs). Unlike discrete self-speculative decoding—which discards rejected drafts and resets them to `[MASK]`—Cache Grab-SSD retains the continuous latent states and denoising progress of all uncommitted tokens, and evenly staggers the local clocks of newly admitted prior tokens between the newest retained position $u_b$ and $1 - 1/N$.

### A Worked Example
Consider a ClockDLM with window size $S=4$ and per-position budget $N=4$ that has already cached 4 clean tokens, with active window positions $[5, 6, 7, 8]$ at local clocks $(0.25, 0.50, 0.75, 1.00)$. Under standard decoding, one denoiser call drives position 5 to local time 0 and commits it, advances positions $[6, 7, 8]$ to $(0.25, 0.50, 0.75)$, and admits position 9 at $1.00$; the next forward pass processes clean token 5 concatenated with noisy tokens $[6, 7, 8, 9]$ so caching and denoising happen in one call.

With Cache Grab-Confidence ($\eta = 0.8$), suppose after that step position 5 reaches time 0 and the top-1 probabilities for positions 6, 7, and 8 are 0.92, 0.65, and 0.91. Because position 7 falls below $\eta$, the longest eligible prefix is $\{5, 6\}$: both tokens are committed to the KV cache, positions 7 and 8 shift left with their existing noisy latents and ages preserved, and positions 9 and 10 enter from the prior. With Cache Grab-SSD, the diffusion pass drafts $[5, 6, 7, 8]$ and the AR pass verifies them; if positions 5 and 6 match AR predictions while position 7 disagrees, the sampler commits drafted tokens 5–6 plus the AR correction at position 7 (3 tokens in one iteration), keeps position 8's denoised latent, and staggers newly admitted positions $[9, 10, 11]$ evenly between position 8's clock and $1 - 1/N$.

### Loss & Training
ClockDLMs minimize the continuous-time ($T \to \infty$) Clock Diffusion variational upper bound consisting of the Gaussian prior KL $\mathcal{L}_{\text{prior}}$, the sliding-window reconstruction term $\mathcal{L}_{\text{recons}}^{\infty,\text{SW}}$, and the continuous-time diffusion integral:

$$\mathcal{L}_{\text{diffusion}}^{\infty,\text{SW}} = \frac{L+S-1}{S}\int_{0}^{1}\mathbb{E}_{q(\mathbf{z}_t^{1:L}\mid\mathbf{x}^{1:L})}\!\left[\sum_{\ell\in\mathcal{A}_{t^+}}-\frac{1}{2}\mathrm{SNR}'(u^\ell(t))\,\|\mathbf{e}^\ell - \mathbf{e}_\theta^\ell(\mathbf{z}_t^{\mathcal{A}_{t^+}}, \mathbf{x}^{\mathcal{C}_t})\|_2^2\right]dt$$

The training recipe adopts key components from RePlaid alongside targeted stabilization changes: a learnable $d=16$ token embedding bottleneck $E \in \mathbb{R}^{V \times d}$ with unit-$L^2$-normalized rows; a variance-preserving negative log-SNR schedule $\gamma_t = -\log\mathrm{SNR}(t)$ learned jointly with the denoiser (monotone MLP with learned endpoints on OpenWebText, and a 32-knot monotone log-slope spline with frozen endpoints on TinyGSM and CNN/DailyMail for conditional stability); and an analytic Gaussian output logit prior $\pi_t^\ell = \frac{\alpha_t^\ell}{(\sigma_t^\ell)^2} E \mathbf{z}_t^\ell$ combined with logit soft-capping ($\kappa = 30$) via $\mathbf{x}_\theta^\ell = \mathrm{softmax}(\kappa\tanh(h_\theta^\ell/\kappa) + \pi_t^\ell)$. Self-conditioning is applied to 25% of each training batch, and global batches are dynamically split between diffusion and reconstruction losses based on running standard-deviation estimates so both terms are estimated unbiasedly without doubling backbone forwards.

## Key Experimental Results

### Main Results
The authors evaluate ClockDLMs against autoregressive, discrete diffusion, and continuous diffusion baselines across unconditional language modeling (OpenWebText, 12-layer DiT, 1M steps, $L=1024$), math code generation (trained on TinyGSM, evaluated zero-shot pass@1 on GSM8K, 12-layer DiT, 250k steps, $L=512$), and summarization (CNN/DailyMail, 28-layer Qwen3-style decoder trained from scratch, $L=768$).

| Benchmark / Metric | Model Family | Representative Model & Config | Core Score | Avg. NFEs/seq ($\downarrow$) |
|---|---|---|---|---|
| OpenWebText (PPL $\downarrow$) | Autoregressive | Autoregressive Baseline | 17.5 | — |
| OpenWebText (PPL $\downarrow$) | Discrete Diffusion | MDLM / BD3LM ($S=16$) / BD3LM ($S=4$) | 23.1 / 22.3 / 20.7 | — |
| OpenWebText (PPL $\downarrow$) | Continuous Diffusion | Plaid / CADD / RePlaid | 24.4 / 23.1 / 21.3 | — |
| OpenWebText (PPL $\downarrow$) | Ours | B-ClockDLM ($S=16$ / $S=4$) | 20.8 / 20.2 | — |
| OpenWebText (PPL $\downarrow$) | Ours | **ClockDLM ($S=16$ / $S=4$)** | **20.6 / 19.5** | — |
| GSM8K (0-shot pass@1 $\uparrow$) | Autoregressive | Autoregressive Baseline | 64.3% | 158.4 ± 48.7 |
| GSM8K (0-shot pass@1 $\uparrow$) | Discrete Diffusion | MDLM+SAR ($S=32$) / BD3LM ($S=32$) / SW-SetDLM | 53.1% / 61.8% / 52.0% | 184.1 / 177.7 / 174.1 |
| GSM8K (0-shot pass@1 $\uparrow$) | Continuous Diffusion | $\mathbb{S}$-FLM / FMLM+ (MDLM Init) / RePlaid | 18.0% / 34.7% / 44.5% | 1024.0 / 39.2 / 1025.0 |
| GSM8K (0-shot pass@1 $\uparrow$) | Ours | B-ClockDLM ($S=32$) / ClockDLM ($S=32$) | 54.3% / 59.6% | 190.1 / 188.1 |
| GSM8K (0-shot pass@1 $\uparrow$) | Ours | ClockDLM + Cache Grab-Conf. ($\eta=0.7$) | 60.0% | 59.5 ± 27.6 |
| GSM8K (0-shot pass@1 $\uparrow$) | Ours | **ClockDLM + Cache Grab-SSD** | **67.6%** | **35.5 ± 21.6** |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | Autoregressive | Autoregressive | 35.9 / 14.8 / 25.0 | 73.1 ± 13.4 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | Discrete Diffusion | MDLM ($S=64$) / BD3LM ($S=32$) / SW-SetDLM ($S\le 64$) | 40.1 / 18.1 / 27.2; 39.4 / 17.5 / 27.0; 39.7 / 17.9 / 27.8 | 128.0 / 110.7 / 72.2 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | Continuous Diffusion | RePlaid ($T=1024$ / $T=128$) | 32.2 / 12.7 / 22.1; 30.4 / 11.1 / 20.7 | 1025.0 / 129.0 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | Ours | B-ClockDLM ($S=64$) / **ClockDLM ($S=32$)** | 34.3 / 12.7 / 22.9; **36.0 / 14.1 / 23.8** | 120.2 / **120.3** |

### Ablation Study
The table below consolidates GSM8K ablations across block vs. sliding window clocks, window width $S$, Cache Grab-Confidence threshold $\eta$, and joint AR + diffusion training (evaluated with standard diffusion decoding to isolate the training loss effect; from Tables 7 and 8):

| Ablation Config | NFEs/seq ($\downarrow$) | GSM8K pass@1 ($\uparrow$) | Note |
|---|---|---|---|
| B-ClockDLM ($S=32$, standard) | 190.1 ± 47.3 | 54.3% | Block lockstep denoising trails sliding window by 5.3 pts |
| B-ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.7$) | 71.1 ± 33.7 | 53.4% | Whole-block commit yields 2.7× speedup, -0.9 pt |
| ClockDLM ($S=32$, standard) | 188.1 ± 44.8 | 59.6% | Sliding-window baseline |
| ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.85$) | 82.3 ± 32.0 | 58.8% | 2.3× speedup with minimal accuracy drop |
| ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.7$) | 59.5 ± 27.6 | 60.0% | 3.2× fewer NFEs with +0.4 pt accuracy |
| ClockDLM ($S=64$, standard / $\eta=0.7$) | 219.1 / 78.4 | 55.6% / 53.6% | Larger window lowers accuracy; 2.8× speedup costs 2.0 pts |
| Diffusion-only vs. Joint AR+Diff. ($S=4$, std. diff.) | 161.5 / 160.4 | 65.7% / 66.6% | +0.9 pt from joint loss; standard diffusion beats AR (64.3%) |
| Diffusion-only vs. Joint AR+Diff. ($S=8$, std. diff.) | 165.0 / 164.5 | 63.8% / 67.2% | +3.4 pts without extra NFEs |
| Diffusion-only vs. Joint AR+Diff. ($S=32$, std. diff.) | 188.1 / 187.4 | 59.6% / 63.5% | +3.9 pts under standard diffusion sampling |
| Diffusion-only vs. Joint AR+Diff. ($S=64$, std. diff.) | 219.1 / 219.5 | 55.6% / 61.3% | Largest joint-training gain (+5.7 pts) at wider windows |

### Key Findings
- **New state-of-the-art diffusion likelihood bound**: On OpenWebText, ClockDLM ($S=4$) achieves 19.5 variational PPL, outperforming both full-sequence continuous RePlaid (21.3) and block discrete diffusion BD3LM ($S=4$, 20.7), closing roughly 38% of the remaining gap between BD3LM and the AR baseline (17.5).
- **Sliding windows consistently beat block continuous diffusion**: At matched window sizes, ClockDLM outperforms B-ClockDLM on OpenWebText PPL (19.5 vs. 20.2 at $S=4$), GSM8K accuracy (59.6% vs. 54.3% at $S=32$; 55.6% vs. 49.1% at $S=64$), and Cache Grab-Confidence speedup (3.2× vs. 2.7× at $S=32$), showing that staggered left-to-right denoising within the active window better matches language structure.
- **Joint AR + diffusion training benefits diffusion decoding itself**: Even when evaluated with standard diffusion sampling (SSD disabled), adding the AR auxiliary loss boosts GSM8K pass@1 by 0.9 to 5.7 points across all window sizes $S \in \{4,8,16,32,64\}$, enabling $S=4$ and $S=8$ models to beat the pure AR baseline without speculative verification.
- **Remaining gaps in summarization and ultra-low-NFE open-ended text**: On CNN/DailyMail, ClockDLM ($S=32$) decisively outperforms RePlaid (ROUGE-1 36.0 vs. 32.2 with ~8.5× fewer NFEs) and matches AR (35.9), yet trails masked discrete diffusion baselines (39.4–40.1 ROUGE-1). On OpenWebText MAUVE (Appendix G.1), ClockDLM beats RePlaid at higher NFE budgets (~512+), whereas at very low budgets (e.g., ~256 total NFEs) its per-token denoising budget drops to ~16 steps and trails full-sequence RePlaid.

## Highlights & Insights
- **Token-causal clean prefixes unify sliding-window diffusion, KV caching, and variable-stride commits**: Tightening the clean-to-clean attention quadrant from block-causal to token-causal removes block-boundary stalls and makes both confidence-based prefix committing and self-speculative verification plug directly into standard Transformer KV caches.
- **Sorted random window times during training future-proof the denoiser for Cache Grab**: Rather than training exclusively on rigid $1/S$-spaced local clocks, sampling uniform per-token times and sorting within each width-$S$ group prepares the model for the irregular inter-token time offsets produced by training-free early committing.
- **Progress-preserving self-speculative decoding exploits continuous latents**: Whereas discrete SSD resets rejected draft tokens back to `[MASK]`, Cache Grab-SSD keeps the partially denoised continuous embeddings of uncommitted tokens and staggers newly admitted clocks around them, achieving ~5× fewer NFEs while preserving exact AR output fidelity.
- **Constant-pass unbiased rolling validation**: Evaluating the exact sliding-window reconstruction bound naively requires $L$ forward passes per sequence; randomizing the window offset $\rho$ and scaling group-head losses by $S$ recovers an unbiased estimate of the exact $L$-term bound at fixed validation cost.

## Limitations & Future Work
- **Reduced decoding-order flexibility**: Imposing a left-to-right semi-autoregressive bias trades away the arbitrary-order infilling and global editing capabilities of full-sequence diffusion models.
- **Small model scale and scratch-only training**: All experiments train relatively small backbones from scratch (12-layer DiTs and a narrow 28-layer Qwen3-style decoder), leaving billion-parameter scaling behavior and warm-starting from pretrained AR or discrete diffusion checkpoints untested.
- **Task-specific and low-NFE trade-offs**: Continuous ClockDLMs still lag discrete masked diffusion by 3–4 ROUGE-1 points on CNN/DailyMail summarization, and suffer when total NFE budgets are too small to afford enough per-token denoising steps in open-ended generation.
- **Future directions**: The authors highlight any-order sliding windows, larger-scale training, adaptation from pretrained AR or discrete diffusion models, and hybrid discrete-continuous parameterizations.

## Related Work & Insights
- **vs RePlaid (Yang et al., 2026) / Plaid (Gulrajani et al., 2023)**: ClockDLM inherits RePlaid's $d=16$ normalized embedding bottleneck, learned noise schedule, analytic logit prior, and batch splitting, but replaces full-sequence fixed-length diffusion with sliding-window local clocks and fused KV caching, delivering large gains on OpenWebText (19.5 vs. 21.3 PPL) and GSM8K (59.6% vs. 44.5%, or 67.6% with SSD).
- **vs BD3LM (Arriola et al., 2025a) / SW-SetDLM (Arriola et al., 2026)**: Those works introduced semi-autoregressive block/set decoding and $2L$ vectorized training for discrete masked diffusion; Clock Diffusion generalizes SAR diffusion to continuous Gaussian embeddings with token-causal sliding windows, surpassing BD3LM on OpenWebText PPL and beating both on GSM8K with Cache Grab-SSD, while discrete masked diffusion remains stronger on CNN/DailyMail.
- **vs Rolling Diffusion (Ruhe et al., 2024) / Diffusion Forcing (Chen et al., 2024)**: Prior rolling and position-dependent noise schedules targeted continuous domains such as video; Clock Diffusion adapts the concept to discrete language modeling, derives the full discrete-data variational bound including reconstruction, and adds vectorized $2L$ training, fused KV caching, and Cache Grab samplers.
- **vs Nemotron-Labs-Diffusion (Fu et al., 2026) / Fast-dLLM (Wu et al., 2025)**: Both introduced confidence-threshold decoding and self-speculative decoding for discrete diffusion; Clock Diffusion adapts these accelerators to continuous sliding-window generation while preserving the denoising progress of rejected draft positions.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively brings position-dependent local clocks, causal-prefix vectorized training, fused KV caching, and progress-preserving SSD to continuous diffusion LMs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers likelihood, math reasoning, and summarization with thorough NFE/accuracy ablations, though limited to small models trained from scratch.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivation of the variational bound and detailed appendices covering unbiased validation and fused attention masks make the work easy to follow and reproduce.
- Value: ⭐⭐⭐⭐⭐ Establishes the first practical semi-autoregressive continuous diffusion LM with KV caching that beats block discrete diffusion on perplexity, providing a strong foundation for future continuous DLM research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion.md)
- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)

</div>

<!-- RELATED:END -->
