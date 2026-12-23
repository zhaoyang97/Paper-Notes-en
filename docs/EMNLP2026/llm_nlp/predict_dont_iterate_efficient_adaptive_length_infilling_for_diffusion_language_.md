---
title: >-
  [Paper Note] Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models
description: >-
  [EMNLP 2026][LLM (Other)][diffusion language models] Addressing the rigid fixed-length constraint and prohibitive search overhead of diffusion language models (DLMs) on text infilling, PILL decouples the task into single-pass length probing and single-pass post-hoc scoring alongside position-interpolated multi-slot parallel decoding, outperforming the strongest baseline by +4.8 pass rate on code and +6.0 BLEU-2 on text at 1.82× faster speed without requiring any preset initia…
tags:
  - "EMNLP 2026"
  - "LLM (Other)"
  - "diffusion language models"
  - "text infilling"
  - "adaptive-length decoding"
  - "length probing"
  - "parallel decoding"
content_hash: e5930dd40268247b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/) for clean math rendering, diagrams, and cross-venue search.

# Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models

**Conference**: EMNLP 2026  
**Paper**: https://aclanthology.org/2026.emnlp-main.1053/  
**Code**: [https://github.com/Hsu1023/PILL](https://github.com/Hsu1023/PILL)  
**Area**: LLM (Other)  
**Keywords**: diffusion language models, text infilling, adaptive-length decoding, length probing, parallel decoding  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/](https://en.papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/)  

## TL;DR
Addressing the rigid fixed-length constraint and prohibitive search overhead of diffusion language models (DLMs) on text infilling, PILL decouples the task into single-pass length probing and single-pass post-hoc scoring alongside position-interpolated multi-slot parallel decoding, outperforming the strongest baseline by +4.8 pass rate on code and +6.0 BLEU-2 on text at 1.82× faster speed without requiring any preset initial length.

## Background & Motivation
Diffusion Language Models (DLMs) generate text via non-autoregressive, iterative unmasking across discrete state spaces. Unlike conventional autoregressive (AR) models that decode left-to-right under causal masking, DLMs naturally employ full bidirectional attention, allowing every token to condition simultaneously on both left and right contexts. This characteristic makes DLMs inherently well-suited for text infilling—generating a missing middle span given a prefix and a suffix. However, standard DLM decoding requires fixing the exact number of mask positions $L$ before inference begins. In real-world infilling tasks such as code completion or sentence editing, the gold target length is unknown beforehand and varies drastically across instances. Crucially, DLM generation is acutely sensitive to the span length: even a deviation of one or two tokens can disrupt syntactic continuity, break indentation, or cause code generation to fail.

Existing efforts to introduce dynamic or adaptive lengths into DLMs remain bottlenecked by two severe drawbacks. First, they suffer from high sensitivity to the initial length: methods such as CAL and DAEDAL require an initial length $L_0$ to seed their search. Because their search trajectories often become trapped in local minima near that initial value, performance fluctuates wildly across different choices of $L_0$. Second, they impose substantial inference overhead: previous techniques either interleave explicit single-token insertion/deletion operations during the diffusion process or repeatedly probe denoising confidence over early decoding steps, incurring dozens of extra forward passes and doubling or tripling inference latency.

To resolve this dilemma, this work fundamentally shifts from the traditional paradigm of iteratively searching for a length during denoising to a direct prediction paradigm. **The core idea is to directly probe the target length from a single mask token's bidirectional hidden state, decode a local candidate set in parallel via slot-wise attention and position-ID interpolation at near single-slot cost, and commit to the optimal span using a single-pass block-causal post-hoc score.**

## Method

### Overall Architecture
PILL (Probing-based InfiLling with preset-Length-free decoding) freezes the DLM backbone entirely and operates in three modular stages with only two additional forward passes:
1. **Stage I: Length Probing**. A single mask token $[M]$ is inserted between the prefix $P$ and suffix $S$. Through a single forward pass, a lightweight MLP probe reads the bidirectional hidden state at the mask position to predict the optimal length $\hat{L}$, which is expanded into a candidate window $\{\hat{L}-r, \dots, \hat{L}+r\}$.
2. **Stage II: Multi-slot Parallel Decoding**. The $N = 2r + 1$ candidate lengths are packed into a single sequence alongside the shared context. By enforcing slot-wise attention masking and linear position-ID interpolation, all candidate spans are denoised simultaneously in parallel at almost the cost of decoding a single candidate.
3. **Stage III: Post-hoc Selection**. To overcome the lack of autoregressive token likelihoods in DLMs, a block-causal attention mask is constructed to evaluate internal fluency and sparse suffix continuation across all decoded candidates in a single scoring pass, selecting the globally most coherent span.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prefix P and Suffix S"] --> B["Stage I: Bidirectional Length Probing<br/>Single [M] token + 3-layer MLP predicts L_hat"]
    B --> C["Candidate Window Expansion<br/>Expand to N = 2r + 1 candidate lengths"]
    C --> D["Stage II: Multi-slot Position-Interpolated Parallel Decoding<br/>Shared context + slot-wise isolation + RoPE interpolation"]
    D --> E["Stage III: Single-Pass Block-Causal Post-hoc Selection<br/>Weighted combination of inner coherence and sparse suffix continuation"]
    E --> F["Output Best Selected Infilled Span"]
```

### Key Designs

**1. Bidirectional Length Probing: Eliminating Sensitivity to Preset Initial Lengths**
Prior adaptive infilling frameworks rely on an arbitrarily preset initial length $L_0 \in \{4, 8, 16, 32\}$ and perform greedy confidence adjustments. When $L_0$ is poorly chosen, the model gets stuck in suboptimal local minima. PILL takes advantage of the DLM's native bidirectional attention: inserting a single mask token between prefix and suffix, $x_{\text{probe}} = P \oplus [M] \oplus S$, allows the hidden representation $h_{[M]}$ to aggregate global contextual cues from both sides in a single forward pass. To enrich the boundary semantics, the probe representation concatenates the mean-pooled representations of the last 4 prefix tokens, the mask token, and the first 4 suffix tokens: $h = [\text{MeanPool}(h_{p-4:p-1}); h_{[M]}; \text{MeanPool}(h_{s:s+3})] \in \mathbb{R}^{3d}$. A lightweight 3-layer MLP $f_\phi$ then directly predicts the target length in log-space:
$$\hat{L} = \left\lfloor \exp(f_\phi(h)) \right\rceil$$
Predicting the logarithm of the length guarantees positive integer predictions and mitigates bias on long-tailed length distributions. This design completely eliminates manual initialization and adds only one initial forward pass.

**2. Slot-Wise Attention and Position-ID Interpolation: Zero-Gap Parallel Decoding**
Because infilling is highly sensitive to the span length, the probe estimate $\hat{L}$ is expanded within radius $r$ ($r=2$, yielding $N=5$ candidate lengths $\{\hat{L}-2, \dots, \hat{L}+2\}$). Decoding these sequentially would multiply the latency by $N$. PILL organizes the sequence as $P \oplus [M]^{\hat{L}} \oplus S \oplus [S_1] \dots [S_N]$, sharing the prefix and suffix context while isolating each slot $S_j$ with a slot-wise attention mask so that slots do not attend to each other.
Crucially, when assigning position IDs to candidate slots of differing lengths $\ell_j$, padding them to the left or right leaves a positional gap next to the prefix or suffix. The authors identify that DLMs with Rotary Position Embedding (RoPE) treat such gaps as remaining unfilled space, causing severe under-generation (e.g., generating only the first token of a two-token answer). To solve this, PILL anchors the suffix at $p_S = p_P + \hat{L} + 1$ and linearly interpolates the position IDs for each slot $S_j$ across the shared interval $[p_P + 1, p_S - 1]$:
$$\text{pos}(S_j, k) = (p_P + 1) + (k - 1) \cdot \frac{\hat{L} - 1}{\ell_j - 1}$$
Continuous non-integer RoPE coordinates seamlessly bridge the gap, preventing positional distortion and allowing all candidate slots to reuse the shared context's KV-cache across all iterative denoising steps.

**3. Block-Causal Masking and Sparse Suffix Scoring: Single-Pass Unbiased Verification**
DLMs predict masked tokens rather than next-token causal likelihoods, meaning standard sequence log-probabilities cannot be read from committed tokens, and full Pseudo-Log-Likelihood (PLL) requires $O(L)$ forward passes. PILL designs an inclusive-causal visible block $v = C_j \oplus \tilde{S}$ accompanied by mask scoring probes $\mu$. In the attention mask, visible token $v_k$ attends only to $P$ and $v_{\le k}$, while probe token $\mu_k$ attends strictly to $P$ and $v_{< k}$ (never to $v_k$ itself or subsequent tokens). This setup prevents label leakage and enables reading $\log p_\theta(v_k \mid P, v_{<k})$ directly from the probes in a single forward pass.
The scoring objective balances the candidate's internal fluency against how smoothly the suffix continues from it:
$$j^\star = \arg\max_j \left[ \alpha \cdot \frac{1}{\ell_j}\sum_{k=1}^{\ell_j} \log p_\theta(c_k \mid P, c_{<k}) + (1-\alpha) \cdot \frac{1}{m}\sum_{t=1}^m \log p_\theta(\tilde{s}_t \mid P, C_j, s_{<t}) \right]$$
To suppress distant noise and minimize computation, the evaluated suffix $\tilde{S}$ uses a sparse selection strategy combining the immediate transition tokens (suffix head) and the suffix tokens receiving the highest cross-attention from the infill region during Stage II, capped at $m \in [4, 8]$ tokens. All $N$ candidates are packed and scored simultaneously using block-wise isolation in exactly one forward pass.

### Loss & Training
The DLM backbone remains completely frozen. The standalone 3-layer MLP probe (hidden dimensions 512, 128, GeLU activation) is trained on 196k self-supervised infilling examples constructed from public code repositories (Py150, LeetCode, CodeContests) and text corpora (C4) by randomly masking spans. It is optimized using AdamW (learning rate $1 \times 10^{-3}$, weight decay $1 \times 10^{-4}$, MSE loss) for 50 epochs in approximately 100 minutes on a single NVIDIA A40 GPU. Once trained, the probe is amortized and transferred across all downstream infilling tasks without further modification.

## Key Experimental Results

### Main Results
PILL was thoroughly evaluated across five prominent diffusion language models (LLaDA-8B-Base/Instruct, LLaDA-MoE-Base, Dream-7B-Base, and Dream-Coder-7B-Base) on eight code and text infilling benchmarks. Baselines include fixed-length backbone decoding, DAEDAL, and CAL (averaged across initial lengths $L \in \{4, 8, 16, 32\}$).

| Model & Method | Human-S (Pass@1) | Human-M (Pass@1) | MBPP-S (Pass@1) | MBPP-M (Pass@1) | Java (Pass@1) | C/C++ (Pass@1) | WikiText (BLEU-2/ROUGE-L) | Arxiv (BLEU-2/ROUGE-L) |
|---|---|---|---|---|---|---|---|---|
| **LLaDA-8B-Base** | | | | | | | | |
| Backbone (Fixed Avg) | 44.68 | 15.92 | 37.45 | 20.45 | 34.09 | 34.84 | 19.90 / 34.48 | 13.23 / 30.30 |
| DAEDAL | 44.99 | 16.76 | 38.86 | 22.48 | 35.34 | 36.03 | 10.82 / 20.78 | 6.65 / 16.61 |
| CAL | 64.74 | 24.61 | 54.49 | 32.21 | 50.31 | 49.22 | 23.00 / 37.25 | 15.69 / 32.69 |
| **PILL (Ours)** | **71.35** | **28.20** | **57.49** | **38.19** | **57.10** | **54.57** | **29.29 / 44.96** | **20.28 / 39.82** |
| *PILL (Oracle)* | *81.90* | *38.54* | *71.56* | *50.92* | *60.98* | *60.08* | *41.51 / 56.76* | *29.35 / 50.43* |
| **LLaDA-MoE-Base** | | | | | | | | |
| Backbone (Fixed Avg) | 45.84 | 16.43 | 40.42 | 22.56 | 34.53 | 34.92 | 17.23 / 31.51 | 13.04 / 29.69 |
| CAL | 67.79 | 25.96 | 58.32 | 34.45 | 53.06 | 50.41 | 19.39 / 33.75 | 14.78 / 31.25 |
| **PILL (Ours)** | **71.44** | **31.92** | **58.52** | **43.12** | **55.76** | **55.23** | **25.76 / 41.84** | **19.13 / 38.30** |
| **Dream-Coder-7B** | | | | | | | | |
| Backbone (Fixed Avg) | 49.64 | 19.00 | 43.94 | 25.62 | 36.89 | 37.66 | - | - |
| CAL | 68.56 | 28.24 | 61.35 | 38.91 | 51.14 | 49.28 | - | - |
| **PILL (Ours)** | **71.35** | **32.14** | **62.59** | **47.28** | **59.87** | **59.01** | - | - |

On inference efficiency (measured on HumanEval-S with LLaDA-8B-Base), PILL introduces only 2.0 extra forward passes, achieving 1.18s latency per sample (+7% wall-clock time over fixed-length backbone at 1.10s). In comparison, CAL requires 13.79 extra forward passes and takes 2.13s (+94%), and DAEDAL takes 2.29s (+117%). PILL is **1.82× faster** than the strongest baseline CAL while improving accuracy by 6.6 points.

### Ablation Study
Ablations on HumanEval-S isolate the impact of position-ID layout, candidate selection strategies, and length prediction accuracy:

| Ablation Dimension | Configuration / Variant | Pass@1 / Metric | Note & Analysis |
|---|---|---|---|
| **Position-ID Design (Stage II)** | Left-padding | 28.2 (Oracle: 73.2) | Gap on suffix side induces under-generation |
| | Right-padding | 31.6 (Oracle: 74.2) | Gap on prefix side causes truncated generation |
| | **Interpolation (Ours)** | **51.6 (Oracle: 81.9)** | **Zero-gap RoPE interpolation aligns both boundaries** |
| | Independent Single-Slot (Upper Bound) | 52.9 (Oracle: 83.6) | Parallel multi-slot achieves near-identical generation quality |
| **Post-hoc Selection (Stage III)** | Random Candidate | 51.62 | Fails to reliably identify correct completions |
| | Center Predicted Length Only ($\hat{L}$) | 66.02 | Solid baseline, but lacks candidate search tolerance |
| | Inner Score Only ($\alpha = 1.0$) | 69.02 | Evaluates local fluency but ignores suffix transition |
| | Suffix Score Only ($\alpha = 0.0$) | 63.99 | Over-fits to continuation while losing internal coherence |
| | **Inner + Suffix Score ($\alpha = 0.5$)** | **71.35** | **Best balance of internal logic and natural continuation** |
| **Length Estimation (Stage I)** | CAL ($l=4$) | MAE 3.56 / Acc@5 79.1% | Heavily degraded at $l=32$ (MAE 24.13, Acc@5 3.3%) |
| | **PILL (Ours, Preset-Free)** | **MAE 2.50 / Acc@5 86.4%** | **Lowest MAE, covering the gold length within $r=2$ in 86.4% cases** |

### Key Findings
- **Multi-Slot Decoding Matches Independent Single-Slot Quality**: Parallelizing 5 candidate slots under slot-wise attention achieves 51.6 Pass@1 (and 81.9 Oracle Pass@1), virtually matching the 52.9 Pass@1 (and 83.6 Oracle) of decoding each candidate in isolated individual sequences, confirming that slot isolation causes zero representation bleed.
- **RoPE Interpolation Fixes the Under-Generation Phenomenon**: DLMs anchor predictions tightly to position IDs. Left- or right-padding introduces position ID discontinuities, causing the model to interpret the gap as unfilled space and truncate valid tokens. Continuous linear interpolation eliminates this artifact completely.
- **Error Breakdown Identifies Selection Headroom**: Error analysis reveals that 24.3% of failures are due to probe coverage, 3.6% to candidate generation, and 11.4% to post-hoc selection. The sizable gap between PILL (71.35) and PILL-Oracle (81.90) indicates that the multi-slot candidate pool almost always contains the correct solution, leaving post-hoc candidate reranking as the primary area for future improvement.

## Highlights & Insights
- **Predicting via Inherent Bidirectional State Instead of Iterative Searching**: Instead of perturbing canvas lengths during sampling or repeatedly estimating early confidence, PILL exploits the fact that a single mask token's bidirectional state already aggregates the contextual capacity required by prefix and suffix, compressing expensive search loops into a single probe pass.
- **Exploiting Continuous RoPE Dynamics for Seamless Candidate Multiplexing**: Recognizing that RoPE easily handles fractional position IDs, PILL maps diverse candidate lengths into a unified positional span. This not only avoids positional gap artifacts but also allows all candidate slots to fully share context KV-caches during iterative denoising.
- **Block-Causal Probing for Zero-Leakage DLM Reranking**: By framing candidate selection with causal attention probes within a bidirectional architecture, PILL extracts exact next-token log-probabilities for multiple sequences simultaneously in a single forward pass without label leakage.

## Limitations & Future Work
- **Handling Multi-Span and Repo-Level Code Refactoring**: While PILL successfully demonstrates multi-span infilling on MBPP benchmarks, practical software engineering tasks involving complex nested spans or repository-level patches across multiple files remain unexplored.
- **Scalability to Very Large DLMs**: The empirical validation was conducted on 7B/8B parameter models. Whether the linear probing properties and candidate selection dynamics scale smoothly to 100B+ diffusion language models warrants further study.
- **Selection Selector Headroom**: While Stage II provides strong candidate coverage, 11.4% of errors stem from Stage III selecting a suboptimal candidate, suggesting that exploring richer bidirectional scoring functions could further close the gap to the oracle upper bound.

## Related Work & Insights
- **vs CAL (Liu et al., 2026)**: CAL relies on early-step denoising confidence to iteratively adjust the infill length. It suffers from severe sensitivity to the preset initial length (e.g., dropping from 70.86 to 50.82 on HumanEval-S when initialized at $L=32$) and requires ~14 extra forward passes. PILL requires no preset length, uses only 2 extra forward passes, and accelerates inference by 1.82×.
- **vs DAEDAL (Li et al., 2025a)**: DAEDAL dynamically expands the generation canvas during inference, but it is fundamentally designed for appending tokens at the end of sequences. On bidirectional infilling tasks with strict suffix boundaries, DAEDAL degrades significantly (even falling below the fixed-length backbone on text). PILL natively enforces dual prefix-suffix anchoring via position interpolation.
- **vs DreamOn (Wu et al., 2026)**: DreamOn achieves variable-length infilling by fine-tuning the DLM with explicit length-changing operations, risking general-purpose degradation and incurring heavy fine-tuning costs. PILL keeps the DLM backbone completely frozen and achieves superior out-of-distribution transfer without fine-tuning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling variable-length infilling into single-pass probing, zero-gap RoPE interpolation parallel decoding, and block-causal scoring is a highly elegant and non-trivial formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 5 models, 8 benchmarks, multi-language code (Python, Java, C/C++), detailed per-stage timing breakdowns, and failure mode analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, insightful illustrations of position-ID gap under-generation, and crisp mathematical definitions throughout.
- Value: ⭐⭐⭐⭐⭐ Solves the fundamental fixed-length restriction of diffusion language models for infilling with negligible overhead (+7% runtime), offering immense practical utility for code and text editing pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Unlocking the Potential of Diffusion Language Models through Template Infilling](../../ACL2026/llm_nlp/unlocking_the_potential_of_diffusion_language_models_through_template_infilling.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](../../NeurIPS2026/llm_nlp/confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[ICLR 2026\] Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models](../../ICLR2026/llm_nlp/dont_settle_too_early_self-reflective_remasking_for_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
