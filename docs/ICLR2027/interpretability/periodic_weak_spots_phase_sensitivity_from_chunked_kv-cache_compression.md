---
title: >-
  [Paper Note] Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression
description: >-
  [ICLR 2027][Interpretability][Phase Sensitivity] Uncovers stride-periodic retrieval failures of up to 40.2 pp in chunked KV-cache compression models like DeepSeek-V4 and traces them to emergent phase specialization in compression gates.
tags:
  - ICLR 2027
  - Interpretability
  - Phase Sensitivity
  - Chunked KV-Cache Compression
  - Phase Specialization
date: 2026-12-18
content_hash: a2c7ee851939197a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/periodic_weak_spots_phase_sensitivity_from_chunked_kv-cache_compression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/periodic_weak_spots_phase_sensitivity_from_chunked_kv-cache_compression/) for clean math rendering, diagrams, and cross-venue search.

# Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression

**Conference**: ICLR 2027  
**arXiv**: [2609.36322](https://arxiv.org/abs/2609.36322)  
**OpenReview**: [https://openreview.net/forum?id=2dhoYgHiC2](https://openreview.net/forum?id=2dhoYgHiC2)  
**Area**: Interpretability  
**Keywords**: Phase Sensitivity, Chunked KV-Cache Compression, Phase Specialization, Causal Intervention, Long-Context Retrieval  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/periodic_weak_spots_phase_sensitivity_from_chunked_kv-cache_compression/](https://en.papernotes.org/ICLR2027/interpretability/periodic_weak_spots_phase_sensitivity_from_chunked_kv-cache_compression/)  

## TL;DR
This paper uncovers *phase sensitivity*—stride-periodic long-context retrieval failures of up to 40.2 percentage points in models using chunked KV-cache compression such as DeepSeek-V4—and explains the phenomenon through controlled pretraining, KV-head causal knockouts, gate-cycling interventions, and gradient-flow theory showing emergent phase specialization.

## Background & Motivation
Long-context inference in Transformers is bottlenecked by the KV cache, whose memory footprint and attention cost scale linearly with context length. Chunked KV-cache compression, as deployed in DeepSeek-V4's Compressed Sparse Attention (CSA), mitigates this overhead by grouping windows of $W$ consecutive tokens at a fixed stride $S$ and summarizing each window into fewer cache entries. Because compression happens during context prefilling before any future query arrives, every compressed summary is query-agnostic and must preserve information that might be requested later.

Imposing fixed-stride windows introduces a new positional coordinate beyond absolute position: a token's *phase*, defined as its index modulo the stride $t \bmod S$. Prepending or deleting just a few unrelated tokens shifts which tokens share a window and alters their within-window offsets without changing the underlying content or relative distance. Standard long-context benchmarks report only position-averaged metrics such as mean Needle-in-a-Haystack (NIAH) accuracy or validation loss, implicitly assuming uniform recall across local alignments. While it is tempting to blame only pairs split across window boundaries, retrieval accuracy fluctuates sharply even among phases that keep keys and values inside the same window.

In DeepSeek-V4 and DeepSeek-V4.1, varying only the length of a decorative docstring flips the model's top-1 code completion periodically at the compression stride, and 128K NIAH retrieval accuracy varies by up to 40.2 percentage points across phases. To isolate the root cause, the authors combine phase-controlled evaluation, from-scratch pretraining ablations, causal head interventions, and theoretical analysis of compression dynamics. **Core idea: periodic weak spots in chunked KV-cache compression are not merely window-boundary artifacts, but arise from compression gates developing static offset preferences under gradient flow, which drives asymmetric *phase specialization* across attention heads and makes phase-aware evaluation essential.**

## Method

### Overall Architecture
Rather than proposing a new compression operator, the paper builds a four-stage mechanistic interpretability and theoretical pipeline to diagnose, isolate, and explain phase sensitivity. First, it quantifies stride-periodic recall failures in both open-weight frontier models (DeepSeek-V4/V4.1) and controlled synthetic retrieval via phase-balanced evaluation protocols that equalize depth and distance distributions. Second, it pretrains 26 transformers from scratch on a shared Qwen3-0.6B backbone (3 full-attention baselines and 23 compression variants), isolating chunked KV compression as the sole architectural change. Third, it probes internal mechanisms using mean-replacement KV-head knockouts, gate-entropy concentration metrics, and post-hoc gate-cycling interventions to establish a causal link from static gate preferences to within-window retrieval asymmetry. Finally, it analyzes an idealized bigram induction task to prove why optimal compressors concentrate and why gradient flow locks gates into static per-head phases even when future queries are unknown.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Chunked KV-Compressed Models<br/>DeepSeek-V4 & Qwen3 Variants"] --> B["Phase-Controlled Retrieval Protocol<br/>Matched Depth & Dual Padding"]
    B --> C["Parametric KV Compression Kernel Family<br/>23 Variants Pretrained from Scratch"]
    C --> D["Mean-Replacement Knockouts & Gate Concentration<br/>Causal Probing & Gate Cycling"]
    D --> E["Optimization & Gradient-Flow Theory<br/>Hard Selection & Static Collapse"]
    E --> F["Mechanistic Account of Phase Sensitivity"]
```

### Key Designs

**1. Phase-Controlled Retrieval Protocol: Exposing periodic weak spots without depth or distractor confounds**

Naively shifting a target passage to test different phases confounds phase with absolute depth (e.g., Lost in the Middle) and source-to-query distance. To eliminate these confounds, the authors construct controlled single-token key-value NIAH benchmarks: 128K-token prompts with 16,000 key-value pairs grouped modulo 8 for the DeepSeek-V4 family, and 64-pair animal-name retrieval prompts grouped modulo $M = \mathrm{lcm}(4,6,8,12) = 24$ for the Qwen3 family. Prefix filler lengths $L_{\text{pre}}$ are sampled from a conditional distribution built from sums of independent uniform variables, paired with complementary suffix lengths $L_{\text{post}} = 6M - L_{\text{pre}}$. This keeps total prompt length and query position strictly fixed while guaranteeing identical expected depth (72 tokens) and variance (209) across all residue groups.

Because standard Prefix Padding shifts every key-value record together, all distractor phases move in lockstep with the target phase. To rule out distractor-driven artifacts, the authors add an In-sequence Padding protocol that places fixed 24-token outer guards and distributes 126 single-token spacers uniformly across the 63 inter-record gaps. Varying the target's phase while decoupling distractor alignments cleanly isolates the causal effect of the source token's own phase.

**2. Parametric KV Compression Kernel Family: Isolating chunked compression via controlled pretraining**

Since DeepSeek-V4 cannot be retrained without compression, the authors take the 28-layer Qwen3-0.6B architecture as a fixed backbone and vary only the KV-cache compression kernel across 23 pretrained models alongside 3 full-attention baselines. For window $j$ of size $W$ and stride $S$, each token's hidden state at offset $i$ passes through branch-specific payload and gate projections; softmax-normalized gate scores then pool the payloads into one compressed key or value entry:

$$\alpha_{j,i}^{K} = \frac{\exp(Z_i^{K} h_{j,i} + b_i^{K})}{\sum_{u=0}^{W-1} \exp(Z_u^{K} h_{j,u} + b_u^{K})}, \qquad \widehat{K}_j = \sum_{i=0}^{W-1} \alpha_{j,i}^{K} \odot \big(C_i^{K} h_{j,i}\big)$$

The value branch is defined analogously. By systematically sweeping window/stride geometries ($W8/S8$, $W8/S4$, $W8/S6$, $W4/S4$, $W12/S12$), KV-head counts (1/2/4/8), scalar versus vector gates, tied K/V branches, uniform averaging (removing learned gates), NoPE and partial RoPE, QK-norm removal, open-tail local memory, and a faithful DeepSeek-V4 CSA kernel, the study tests whether periodicity tracks window size or stride and whether any single architectural component explains it away.

**3. Mean-Replacement Knockouts & Gate Concentration: Tracing head-level phase specialization and testing causality**

Window boundaries alone cannot explain why phases 0 through 6 in the non-overlapping $W8/S8$ reference model—all of which keep both key and value inside one window—still span over 50 percentage points in accuracy. To inspect internal computation, the authors perform single-KV-head causal knockouts via mean replacement: on a disjoint, phase-balanced calibration set, they record the mean output of each query head reading a given KV head at the final scoring position, then substitute those fixed means during evaluation and measure the relative accuracy drop at each phase. Heterogeneous, phase-concentrated accuracy drops across layers and heads provide direct causal evidence of *phase specialization*.

To connect specialization to compression mechanics, the authors distinguish static from input-dependent gate sharpening using two entropy-based effective offset counts on held-out text: static concentration $\exp(H(\mathbb{E}[\alpha]))$ and mean per-window concentration $\mathbb{E}[\exp(H(\alpha))]$, both ranging from 1 (one-hot) to $W$ (uniform). Gates drifting toward the lower-left diagonal persistently favor the same offsets across all windows. Finally, the authors introduce *gate cycling*: without modifying payload matrices or hidden states, they cyclically shift both gate weights and biases in layers 3–23 by $\delta$ offsets and check whether the retrieval accuracy profile shifts by $\delta$ phases, directly verifying that learned gate preferences causally steer within-window weak spots.

**4. Optimization & Gradient-Flow Theory: Explaining static collapse under unknown future queries**

A central puzzle is why a query-agnostic compressor concentrates on fixed offsets when every phase is equally likely to be queried. The authors analyze an idealized bigram induction model with $L$ non-overlapping chunks of stride $S$, $1 \le H < S$ heads, and vocabulary embeddings exhibiting an anisotropic common component $\kappa$ with error $\varepsilon$. Over an unrestricted pre-query oracle class $\mathcal{G}_{\text{oracle}}$, Theorem 1 proves that for large vocabulary size $N$ and small $\varepsilon$, every global minimizer sets each head's key weights to a one-hot vector at some position $r$ and its value weights to one-hot at $r+1$ in every chunk. Mixing tokens within a window dilutes both chunk-level attention matching and value readout, so hard selection yields a larger cross-entropy gain at the selected phase than the loss incurred elsewhere.

Because Theorem 1 still allows the selected offset to vary across inputs, Theorem 2 analyzes continuous-time gradient flow on linear gates $\mathcal{G}_{\text{linear}}$ under exact geometry ($\varepsilon = 0$) from small random initialization. With high probability, each head's key and value gates converge uniformly across all contexts and chunks to a single fixed adjacent route $(r_h, r_h+1)$, recovering static concentration. The embedding mean acts as an input-independent positional bias along the flow, while inter-head repulsion through the vocabulary normalizer is suppressed to order $O(1/N)$, explaining why different heads can either partition phases or collide depending on random seed.

### Loss & Training
All 26 controlled models share the Qwen3-0.6B backbone (28 layers, hidden width 1,024, 16 query heads, head dimension 128) and are pretrained from scratch on 100B tokens using standard autoregressive cross-entropy loss (BF16, sequence length 2,048, global batch size 1,024, 47,518 steps). Training uses AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1, gradient clipping 1.0) with 2% linear warmup to peak learning rate $2\times 10^{-3}$ and cosine decay to $2\times 10^{-5}$. Compressed models retain an exact local window of $T=16$ raw tokens alongside all causally closed compressed entries inside a single joint attention softmax; the $W8/S8$ 1-KV reference is additionally replicated across seeds 42–45.

## Key Experimental Results

### Main Results
Table 1 summarizes retrieval performance across the DeepSeek-V4/V4.1 family (128K NIAH, 16k pairs, grouped mod 8) and the controlled Qwen3-0.6B models (Prefix Padding, 64 pairs, grouped mod 24). Every chunked-compression model exhibits large, stride-periodic phase gaps, whereas full-attention baselines stay nearly flat (3.1–6.1 pp).

| Model / Config | Window/Stride ($W/S$) | KV Heads | Val. Loss | Mean Acc. (%) | Worst Phase (%) | Phase Gap $\Delta$ (pp) |
|---|---|---|---|---|---|---|
| DeepSeek-V4-Flash (Base) | 8/4 (CSA) | 1 | – | – | – | 40.2 |
| DeepSeek-V4-Flash (Post-trained-0731) | 8/4 (CSA) | 1 | – | – | – | 19.1 |
| DeepSeek-V4-Pro (Base) | 8/4 (CSA) | 1 | – | – | – | 34.8 |
| DeepSeek-V4-Pro (Post-trained-0813) | 8/4 (CSA) | 1 | – | – | – | 14.8 |
| DeepSeek-V4.1-Flash (Post-trained-0910) | S=2 (CSA) | 1 | – | 92.38 | – | 6.1 |
| Qwen3 Full Attention | – | 1 | 2.466 | 18.8 | 17.2 | 3.1 |
| Qwen3 Full Attention | – | 4 | 2.448 | 47.1 | 44.8 | 6.1 |
| Qwen3 Full Attention | – | 8 | 2.437 | 61.1 | 58.4 | 4.3 |
| Qwen3 Compressed Ref. (seed 42) | 8/8 | 1 | 2.478 | 50.6 | 5.7 | 75.3 |
| Qwen3 Compressed (4 KV heads) | 8/8 | 4 | 2.448 | 68.7 | 13.6 | 78.0 |
| Qwen3 Compressed (8 KV heads) | 8/8 | 8 | 2.431 | 59.4 | 9.9 | 71.1 |

### Ablation Study
Table 2 reports key architectural and kernel ablations among the 23 compressed Qwen3-0.6B runs (Prefix Padding, step 47,518), demonstrating that phase sensitivity persists across geometries, gating schemes, positional encodings, and local-memory policies.

| Config / Variant | $W/S$ | KV Heads | Val. Loss | Mean Acc. (%) | Worst Phase (%) | Phase Gap $\Delta$ (pp) | Note |
|---|---|---|---|---|---|---|---|
| Reference (seed 42) | 8/8 | 1 | 2.478 | 50.6 | 5.7 | 75.3 | Within-window phases 0–6 still span >50 pp |
| Overlapping W8/S4 | 8/4 | 1 | 2.467 | 66.9 | 46.2 | 39.8 | Period becomes 4, proving period follows stride $S$ |
| Overlapping W8/S6 | 8/6 | 1 | 2.470 | 53.4 | 38.5 | 31.9 | Period becomes 6; overlap does not remove weak spots |
| Non-overlapping W4/S4 | 4/4 | 1 | 2.469 | 38.5 | 8.0 | 50.5 | Shares 4-token period with W8/S4 |
| Larger window W12/S12 | 12/12 | 1 | 2.487 | 33.0 | 5.0 | 63.2 | Period extends to 12 tokens |
| Uniform averaging | 8/8 | 1 | 2.497 | 12.5 | 4.7 | 19.2 | Gap narrows without learned gates, but persists |
| Vector gates | 8/8 | 1 | 2.478 | 19.4 | 4.0 | 34.0 | Per-channel gating remains strongly phase-sensitive |
| Tied K/V branches | 8/8 | 1 | 2.495 | 21.8 | 3.6 | 39.1 | Shared K/V compression retains periodicity |
| No RoPE (NoPE) | 8/8 | 1 | 2.504 | 29.4 | 5.0 | 40.9 | Confirms RoPE is not required for phase sensitivity |
| Partial RoPE (16 dims) | 8/8 | 1 | 2.482 | 74.2 | 32.9 | 57.2 | Higher mean accuracy, yet worst phase drops to 32.9% |
| Open-tail local memory | 8/8 | 1 | 2.520 | 75.0 | 57.4 | 33.9 | Local-cache policy change leaves weak spots intact |
| DeepSeek-style (vector gates) | 8/4 | 1 | 2.476 | 35.6 | 18.7 | 38.3 | Reproduces 4-token CSA periodicity on Qwen backbone |
| DeepSeek-style (scalar gates) | 8/4 | 1 | 2.473 | 21.5 | 14.2 | 18.7 | Smaller gap, but 4-token cycle remains clear |

### Key Findings
- **Average metrics conceal severe worst-phase failures**: With 8 KV heads, the $W8/S8$ compressed model slightly outperforms its full-attention baseline in validation loss (2.431 vs. 2.437) and nearly matches mean accuracy (59.4% vs. 61.1%), yet collapses to 9.9% on its worst phase compared to 58.4% for full attention. In DeepSeek-V4-Flash-Base's FP8 code-completion test, merely varying the number of `=` characters in a decorative comment flips the preferred token between correct `8` (avg. prob 0.915 when $L \bmod 4 \in \{2,3\}$) and wrong `32` (avg. prob 0.713 when $L \bmod 4 \in \{0,1\}$).
- **Periodicity strictly follows stride and operates within windows**: Across all tested $(W, S)$ pairs, retrieval periodicity matches the compression stride $S$ rather than window width $W$. In $W8/S8$, only phase 7 straddles a window boundary, yet accuracy varies by over 50 pp among phases 0–6 whose pairs share a single window; In-sequence Padding reproduces gaps up to 88.7 pp (4 KV heads), ruling out lockstep distractor shifts.
- **Static gate preferences align with causal knockouts and redirect accuracy under gate cycling**: In the $W8/S8$ reference, key gates in layers 14, 10, and 9 statically concentrate on early, middle, and late window offsets with value gates peaking one offset later, matching their knockout-loss hotspots. Cycling gate parameters in layers 3–23 by $\delta \in \{\pm 1, \pm 2, \pm 3\}$ across five non-overlapping models shifts within-window accuracy as predicted ($R^2 = 0.96\text{–}1.00$ for W12/S12 and $0.88\text{–}1.00$ for W8/S8 seed 42 when excluding boundary phase $S-1$), though boundary accuracy stays $\le 2.9\%$ and overall accuracy drops by 3.3–18.4 pp.

## Highlights & Insights
- **Rigorous confound-free experimental design**: Combining moment-matched conditional filler sampling with In-sequence Padding cleanly decouples source phase from absolute depth, query distance, and distractor alignment, setting a high methodological bar for diagnosing architectural artifacts in long-context LLMs.
- **Closed-loop causal evidence via gate entropy and gate cycling**: Distinguishing static from dynamic gate concentration via $\exp(H(\mathbb{E}[\alpha]))$ vs. $\mathbb{E}[\exp(H(\alpha))]$, and then shifting gate weights post-hoc to move weak spots with $R^2$ up to 0.995, turns correlational circuit observations into direct causal proof.
- **Theoretical clarity on query-agnostic hard selection**: Theorems 1 and 2 illuminate a fundamental tension in compressed attention—averaging tokens in a window simultaneously dilutes attention matching and value readout, so gradient flow naturally drives gates toward static one-hot specialization; this lens transfers directly to sparse attention, memory-slot compression, and state-space architectures.

## Limitations & Future Work
- **No mitigation or architectural fix yet**: The paper focuses on diagnosis and mechanism; gate cycling merely relocates within-window weak spots while degrading overall accuracy by 3.3–18.4 pp. Designing training regularizers or cross-head coordination schemes that equalize phase reliability without sacrificing compression ratio remains open.
- **Incomplete unified account for boundary phases and overlapping windows**: Gate cycling fails to restore the boundary phase ($S-1$), and both uniform averaging (no learned gates) and overlapping windows ($W8/S4$, DeepSeek-style CSA) still show 18.7–39.8 pp phase gaps despite nearly flat phase-folded gate profiles, indicating additional mechanisms beyond static scalar gating.
- **Broader real-world and safety robustness unexplored**: Beyond controlled NIAH and three code-completion prompts, whether meaning-preserving shifts of a few tokens can trigger periodic failures in long-document QA, coding agents, or safety refusal/compliance boundaries warrants systematic downstream evaluation.

## Related Work & Insights
- **vs Chunked KV Compression Methods (Compressive Transformer, LoMA, Activation Beacon, DeepSeek-V4 CSA)**: Prior work optimizes memory and compute efficiency via fixed-stride summary entries; this paper does not propose a new compressor, instead uncovering a shared stride-periodic failure mode that average perplexity and NIAH scores hide.
- **vs Long-Context Position Bias & Evaluation (Lost in the Middle, RULER, Pitfalls of KV Cache Compression)**: Existing analyses focus on macroscopic context depth or overly easy needle benchmarks; phase sensitivity is a microscopic, high-frequency oscillation repeating every 2–12 tokens, orthogonal to context depth and requiring phase-sweep evaluation.
- **vs Retrieval-Head Interpretability (Induction Heads, Retrieval Heads, DuoAttention)**: Earlier studies show that specific heads handle long-context copying and use this to protect retrieval heads from eviction; this work extends head specialization to the phase dimension, linking each head's causal retrieval role to its compression gate's static offset preference.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic discovery, naming, and mechanistic-plus-theoretical explanation of phase sensitivity and phase specialization in chunked KV-cache compression.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans frontier open-weight models (DeepSeek-V4/V4.1) and 26 controlled from-scratch pretraining runs with dual padding protocols, head knockouts, and gate cycling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-paced narrative moving seamlessly from a striking code-flipping demo to controlled ablations, causal interventions, and formal theorems with honest scope boundaries.
- Value: ⭐⭐⭐⭐⭐ Directly reshapes how chunked KV-compression architectures should be benchmarked, audited, and designed for reliable long-context deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] SparK: Query-Aware Unstructured Sparsity with Recoverable KV Cache Channel Pruning](../../AAAI2026/interpretability/spark_query-aware_unstructured_sparsity_with_recoverable_kv_cache_channel_prunin.md)
- [\[ICLR 2027\] LLM Priors and the Direction of Ignorance](llm_priors_and_the_direction_of_ignorance.md)
- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)

</div>

<!-- RELATED:END -->
