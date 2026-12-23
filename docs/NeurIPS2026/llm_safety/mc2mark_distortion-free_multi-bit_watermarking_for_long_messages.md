---
title: >-
  [Paper Note] MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages
description: >-
  [NeurIPS 2026][Safety][LLM Watermark] MC2Mark achieves distortion-free multi-bit watermarking for up to 512-bit messages using multi-channel colored reweighting, multi-layer sequential scaling, and evidence-accumulation detection.
tags:
  - NeurIPS 2026
  - Safety
  - LLM Watermark
  - Multi-Bit Watermarking
  - Distortion-Free
date: 2026-10-31
content_hash: 260214030mc2mark
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/mc2mark_distortion-free_multi-bit_watermarking_for_long_messages/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/mc2mark_distortion-free_multi-bit_watermarking_for_long_messages/) for clean math rendering, diagrams, and cross-venue search.

# MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages

**Conference**: NeurIPS 2026  
**arXiv**: [2602.14030](https://arxiv.org/abs/2602.14030)  
**OpenReview**: [https://openreview.net/forum?id=tAD91Biw8h](https://openreview.net/forum?id=tAD91Biw8h)  
**Paper**: [https://arxiv.org/abs/2602.14030](https://arxiv.org/abs/2602.14030)  
**Area**: Safety  
**Keywords**: LLM Watermarking, Multi-Bit Watermark, Distortion-Free, Long Message Provenance, Multi-Channel Reweighting  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/mc2mark_distortion-free_multi-bit_watermarking_for_long_messages/](https://en.papernotes.org/NeurIPS2026/llm_safety/mc2mark_distortion-free_multi-bit_watermarking_for_long_messages/)  

## TL;DR
MC$^2$Mark introduces multi-channel colored reweighting and multi-layer sequential scaling to achieve mathematically unbiased, distortion-free multi-bit text watermarking for payloads up to 256/512 bits, enabling robust, model-free message recovery that outperforms prior methods by nearly 30%.

## Background & Motivation
As modern large language models generate fluent text indistinguishable from human writing, the risks of misinformation, intellectual property infringement, and academic dishonesty have escalated, making reliable text provenance tracing a foundational requirement for responsible AI. Statistical text watermarking embeds hidden signals into the decoding process using secret keys, enabling detectors to verify machine authorship via statistical hypothesis testing. Early approaches, such as red-green vocabulary partitioning schemes, aggressively skew next-token logits, which degrades language modeling quality and coherence—especially in low-entropy or task-critical contexts. To address this, distortion-free watermarks (e.g., Gumbel-max sampling, DiPmark, and MCmark) ensure that the expectation of watermarked sampling distributions over the secret key space remains mathematically unbiased with respect to the original model distribution.

However, existing distortion-free watermarks are overwhelmingly zero-bit detectors: they merely decide whether a text is watermarked or not, lacking the capacity to encode provenance metadata such as model versions, user identifiers, or timestamps. Multi-bit watermarks address this by embedding payload bits, but prior methods like MPAC or error-correction-based schemes sacrifice the distortion-free property and degrade text fluency. Meanwhile, the few distortion-free multi-bit approaches, notably BiMark, rely on bit-flip reweighting that suffers catastrophic statistical attenuation as payload length grows, causing detection accuracy to drop sharply when message lengths exceed 128 bits. Achieving large message capacity while strictly preserving generative distribution quality remains an open tension in the field.

This paper tackles this bottleneck by formulating multi-bit message embedding as a structured coloring constraint over vocabulary partitions, solving for unbiased probability scaling with explicit overflow compensation, and compounding signals across time and layers. **Core idea: propose MC$^2$Mark, a distortion-free multi-bit watermarking framework that encodes bits via Multi-Channel Colored Reweighting (MCCR) with analytic overflow redistribution to preserve unbiasedness, strengthens signals through segmented random masking and Multi-Layer Sequential Reweighting (MLSR), and recovers long payloads accurately using model-free evidence accumulation.**

## Method

### Overall Architecture
At each autoregressive decoding step $t$, given the base language model distribution $P_M(x_{t+1} \mid \mathbf{x}_{1:t})$ and an $n$-bit binary payload $\mathbf{q} \in \{0, 1\}^n$, MC$^2$Mark modifies the next-token sampling distribution while maintaining the unbiased condition $\mathbb{E}_{k \sim \mathcal{K}}[P_{M,w}(x_{t+1} \mid \mathbf{x}_{1:t}, k)] = P_M(x_{t+1} \mid \mathbf{x}_{1:t})$. The end-to-end generation and detection pipeline comprises four sequential stages:
1. **Segmentation and Masking Whitening**: To avoid combinatorial explosion in permutation space, the $n$-bit message is partitioned into $g$ disjoint segments of length $n' = n/g$. A deterministic key pseudo-randomly selects a segment index and a local mask vector, XOR-ing them to whiten the Hamming weight expectation to $n'/2$;
2. **Multi-Channel Colored Reweighting (MCCR)**: The local payload bits assign green/red colors to vocabulary subsets, scaling green subsets up and red subsets down, and redistributing truncation overflow proportionally across channels to ensure single-layer distortion-freeness;
3. **Multi-Layer Sequential Reweighting (MLSR)**: Sequentially applying $m$ independent MCCR layers at each generation step, chaining distribution adjustments to geometrically amplify watermark signal-to-noise ratio;
4. **Evidence-Accumulation Detection**: Operating without model logits or original payload access, the detector reconstructs keys, masks, and partitions across tokens and layers, records hypothesis hits and exposure opportunities, and performs likelihood ratio decoding to recover the full payload.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Context & n-bit Message Payload"] --> B["Segmentation & Mask Whitening<br/>Extract n' local payload & balance Hamming weight"]
    B --> C["Multi-Channel Colored Reweighting (MCCR)<br/>Green scale amplification + overflow redistribution"]
    C --> D["Multi-Layer Sequential Reweighting (MLSR)<br/>Sequential m-layer scaling for compounded SNR"]
    D --> E["Distortion-Free Token Sampling Output"]
    E --> F["Text Transmission & Potential Perturbation"]
    F --> G["Evidence Accumulation Detector<br/>Reconstruct keys & compute HitRate differential decoding"]
```

### Key Designs

**1. Multi-Channel Colored Reweighting (MCCR): Permutation-Symmetric Distortion-Free Scaling**

To embed multi-bit messages without altering output distributions in expectation, MCCR treats the $n'$-bit local payload vector $\mathbf{c} \in \{0, 1\}^{n'}$ as coloring assignments over vocabulary subsets. The vocabulary $\mathcal{V}$ is partitioned into $n'$ equal disjoint subsets $\mathcal{V}^k = \{V_1^k, \dots, V_{n'}^k\}$. If $c_i = 1$, subset $V_i^k$ is colored green and assigned an amplification scaling factor $\alpha_i^k \ge 1$; if $c_i = 0$, it is colored red with attenuation factor $\alpha_i^k \le 1$. To guarantee unbiasedness over the key space, the scaling factors must satisfy $\mathbb{E}_{\bm{\pi} \in \Pi}[F_i(\bm{\pi}, \mathcal{V}^k)] = 1$ across all binary permutations $\bm{\pi}$ with Hamming weight $l = \sum c_i$ (where $|\Pi| = \binom{n'}{l}$). The ideal target scaling for green subsets is:
$$s^t = \frac{\binom{n'}{l}}{\binom{n'-1}{l-1}} = \frac{n'}{l}$$
However, the total watermarked probability must sum to 1. Given the green probability mass $\beta(\bm{\pi}) = \sum_{i=1}^{n'} \pi_i P_{V_i^k}$, directly applying $s^t$ can exceed 1 when $s^t \beta(\bm{\pi}) > 1$. MCCR defines the feasible green scale as $s^a(\bm{\pi}) = \min(s^t, \frac{1}{\beta(\bm{\pi})})$, leaving an overflow scale $s^o(\bm{\pi}) = s^t - s^a(\bm{\pi})$. To eliminate the truncation bias, MCCR aggregates overflow mass across all permutations $P_{V_i^k}^o = \sum_{\bm{\pi} \in \Pi} \pi_i s^o(\bm{\pi}) P_{V_i^k}$, and allocates the remaining probability mass $1 - s^a(\bm{\pi})\beta(\bm{\pi})$ in exact proportion to each subset's relative overflow probability:
$$\alpha_i^k = F_i(\mathbf{c}, \mathcal{V}^k) = c_i s^a(\mathbf{c}) + \frac{(1 - s^a(\mathbf{c})\beta(\mathbf{c})) P_{V_i^k}^o}{\left(\sum_{j=1}^{n'} P_{V_j^k}^o\right) P_{V_i^k}}$$
Analytic integration over $\Pi$ proves that this exact redistribution compensates for probability clipping, maintaining $\mathbb{E}[\alpha_i^k] = 1$ and guaranteeing mathematical distortion-freeness.

**2. Segmentation and Whitening Masking: Taming Combinatorial Complexity and Payload Bias**

Evaluating the full MCCR scaling directly on an $n$-bit message requires computing across $\binom{n}{l}$ permutation channels, incurring a computational complexity of $\mathcal{O}(2^n / \sqrt{n})$ when $l \approx n/2$. For long payloads ($n \ge 128$), this computation becomes infeasible; furthermore, extreme payloads (e.g., all-zero or all-one strings) distort the scaling balance. MC$^2$Mark resolves this by segmenting the message $\mathbf{q}$ into $g$ disjoint chunks of size $n' = n/g$ (e.g., $n'=4$ or $8$), keeping permutation evaluation within microseconds. At each step $t$, the key deterministically selects a segment index $\text{ind}_t \in \{1, \dots, g\}$ and samples a random masking vector $\mathbf{h}_t \in \{0, 1\}^{n'}$. The local payload is computed via bitwise XOR: $\mathbf{q}'_t = \mathbf{q}_{\text{ind}_t} \oplus \mathbf{h}_t$. This operation acts as a whitening transform, ensuring that the expected Hamming weight remains strictly balanced at $n'/2$. This decoupling makes the computational cost independent of the total payload length, enabling scalable embedding of 256 or 512 bits.

**3. Multi-Layer Sequential Reweighting (MLSR) and Evidence Accumulation: Compounded Signal Gain and Model-Free Recovery**

A single-layer probability nudge yields modest statistical margins against text edits, paraphrasing, and truncation. MC$^2$Mark adopts Multi-Layer Sequential Reweighting (MLSR), applying $m$ independent key derivations $k_t^1, \dots, k_t^m$ sequentially within each decoding step. The initial distribution $P_0$ is updated across $m$ consecutive MCCR passes, where layer $j$ takes $P_{j-1}$ as input. Because each layer is individually unbiased and driven by pseudo-random keys, composite multi-layer reweighting preserves exact distortion-freeness while geometrically boosting the probability mass on green tokens.
During detection, the system operates in a completely model-free manner: it requires no access to base model weights or generation logits. Scanning the generated sequence, the detector reconstructs the keys, segment indices, masks, and vocabulary partitions at each $(t, j)$. Observing next-token $x_{t+1}$ in partition $i^*$ indicates that partition $i^*$ was colored green. Inverting the XOR mask determines the evidence for the global bit index $u^* = (\text{ind}_t^j - 1)n' + i^*$ (supporting $q_{u^*} = 1$ if $(\mathbf{h}_t^j)_{i^*} = 0$, and $q_{u^*} = 0$ otherwise). To account for sampling variance across masks and segments, the detector tracks both hit counters $\mathbf{c}_v^{\text{hit}}$ and total exposure opportunity counters $\mathbf{c}_v^{\text{total}}$, computing normalized empirical hit rates:
$$\text{HitRate}_v(i) = \frac{(\mathbf{c}_v^{\text{hit}})_i}{\max(1, (\mathbf{c}_v^{\text{total}})_i)}, \quad v \in \{0, 1\}$$
Decoding bit $i$ as $\hat{q}_i = 1$ if $\text{HitRate}_1(i) > \text{HitRate}_0(i)$ marginalizes over token entropy variations, extracting long payloads with high fidelity.

### Loss & Training
MC$^2$Mark operates entirely at decoding/inference time, requiring no training, fine-tuning, or auxiliary neural networks:
- **Optimization Constraints**: Strictly adheres to valid simplex normalization $\sum_{i=1}^{n'} \alpha_i^k P_{V_i^k} = 1$ and the unbiased expectation condition $\mathbb{E}_{k \sim \mathcal{K}}[P_{M,w}] = P_M$;
- **Objective Formulation**: Aims to maximize the expected green subset probability mass $J = \mathbb{E}[\sum \alpha_i^k c_i P_{V_i^k}]$, solved closed-form via the heuristic overflow formula;
- **Key Hyperparameters**: The number of reweighting layers $m$ is set to 10 by default (saturating at $m=20$ for long messages); local segment length $n'$ is fixed at small constants (e.g., $4$ or $8$), adjusting the number of segments $g = n/n'$ to support variable payload capacities.

## Key Experimental Results

### Main Results
Experiments were conducted using Qwen2.5-3B-Instruct on four NVIDIA RTX 6000 Ada GPUs across seven benchmark datasets: MMW datasets (book_report, mmw_story, fake_news), dolly_cw, WaterBench datasets (longform_qa, finance_qa), and c4_subset. Generation length was fixed at 512 tokens. MC$^2$Mark was benchmarked against MPAC ($\delta=1.0$ and $\delta=1.5$) and the state-of-the-art distortion-free multi-bit method BiMark across message lengths $n \in \{16, 32, 64, 128, 256, 512\}$.

| Payload Length $n$ | Method | book_report | mmw_story | fake_news | dolly_cw | longform_qa | finance_qa | c4_subset |
|---|---|---|---|---|---|---|---|---|
| **16-bit** | MPAC ($\delta=1.0$) | 89.94% | 96.48% | 91.94% | 79.63% | 77.75% | 78.06% | 88.63% |
| | MPAC ($\delta=1.5$) | 98.31% | 99.61% | 97.94% | 90.81% | 90.13% | 92.22% | 98.19% |
| | BiMark | 99.06% | 99.61% | 98.81% | 94.38% | 97.09% | 97.13% | 99.62% |
| | **MC$^2$Mark (Ours)** | **100.00%** | **100.00%** | **100.00%** | **98.55%** | **100.00%** | **100.00%** | **100.00%** |
| **64-bit** | MPAC ($\delta=1.0$) | 72.03% | 79.00% | 74.23% | 66.80% | 64.43% | 66.27% | 71.88% |
| | MPAC ($\delta=1.5$) | 81.97% | 88.62% | 82.67% | 73.00% | 69.35% | 69.96% | 81.02% |
| | BiMark | 88.13% | 91.67% | 88.40% | 87.76% | 87.43% | 86.08% | 91.77% |
| | **MC$^2$Mark (Ours)** | **99.94%** | **99.71%** | **98.89%** | **99.39%** | **98.97%** | **98.48%** | **99.80%** |
| **128-bit** | MPAC ($\delta=1.0$) | 64.74% | 70.42% | 66.45% | 61.62% | 59.11% | 59.96% | 65.45% |
| | MPAC ($\delta=1.5$) | 74.35% | 80.14% | 72.78% | 68.35% | 66.48% | 66.85% | 74.10% |
| | BiMark | 74.82% | 79.35% | 77.58% | 74.99% | 75.50% | 72.52% | 80.04% |
| | **MC$^2$Mark (Ours)** | **99.38%** | **98.71%** | **96.30%** | **98.39%** | **94.49%** | **95.51%** | **99.55%** |
| **256-bit** | MPAC ($\delta=1.0$) | 60.81% | 63.83% | 60.72% | 57.82% | 55.96% | 56.48% | 60.60% |
| | MPAC ($\delta=1.5$) | 65.81% | 70.42% | 66.75% | 61.86% | 60.86% | 60.69% | 67.25% |
| | BiMark | 57.27% | 60.99% | 58.74% | 57.62% | 56.75% | 53.87% | 60.57% |
| | **MC$^2$Mark (Ours)** | **96.19%** | **97.76%** | **97.41%** | **95.36%** | **95.47%** | **91.34%** | **97.39%** |
| **512-bit** | MPAC ($\delta=1.0$) | 57.55% | 59.37% | 57.74% | 56.38% | 55.77% | 55.64% | 57.71% |
| | MPAC ($\delta=1.5$) | 60.95% | 64.21% | 60.88% | 57.31% | 55.62% | 56.31% | 60.80% |
| | BiMark | 38.19% | 41.18% | 39.79% | 37.77% | 36.68% | 36.82% | 40.62% |
| | **MC$^2$Mark (Ours)** | **92.70%** | **92.69%** | **92.04%** | **91.70%** | **87.24%** | **87.21%** | **92.39%** |

### Ablation Study & Quality Evaluation
The table below details generation quality preservation on BART text summarization and MBart machine translation, alongside robustness under token substitution and neural paraphrasing attacks.

| Evaluation Task / Attack Setting | Method / Config | Primary Metric | Secondary Metric | Perplexity / Notes |
|---|---|---|---|---|
| **Text Summarization (BART)** | No Watermark | BERTScore: 0.3058 | ROUGE-1: 0.3772 | PPL: 6.4155 |
| | MPAC ($\delta=1.5$) | BERTScore: 0.2897 | ROUGE-1: 0.3678 | PPL: 7.4193 (PPL degradation) |
| | BiMark | BERTScore: 0.3172 | ROUGE-1: 0.3850 | PPL: 5.0777 |
| | **MC$^2$Mark (Ours)** | **BERTScore: 0.3065** | **ROUGE-1: 0.3778** | **PPL: 6.3742 (Minimal bias)** |
| **Machine Translation (MBart)** | No Watermark | BERTScore: 0.5436 | BLEU: 20.2038 | - |
| | MPAC ($\delta=1.5$) | BERTScore: 0.5313 | BLEU: 19.0335 | BLEU dropped by 1.17 |
| | BiMark | BERTScore: 0.5460 | BLEU: 20.2671 | - |
| | **MC$^2$Mark (Ours)** | **BERTScore: 0.5480** | **BLEU: 20.6516** | **Fluency fully preserved** |
| **Random Token Replacement (256-bit)** | 10% Replacement | MC$^2$Mark: **92.35%** | MPAC-1.5: 63.94% | BiMark: 55.00% |
| | 30% Replacement | MC$^2$Mark: **75.52%** | MPAC-1.5: 58.67% | BiMark: 45.97% |
| | 50% Replacement | MC$^2$Mark: **60.84%** | MPAC-1.5: 54.37% | BiMark: 41.01% |
| **Dipper Paraphrasing Attack (256-bit)** | Rewrite Perturbation | MC$^2$Mark: **54.90%** | MPAC-1.5: 53.92% | BiMark: 51.30% |

### Key Findings
- **Unprecedented Advantage in Long Payloads**: For 256-bit messages, BiMark degrades to 53%~60% accuracy (near random guess), whereas MC$^2$Mark maintains 91%~97%, outperforming the second-best method by roughly 30%. At 512 bits, BiMark collapses to 36%~41% while MC$^2$Mark retains 87%~92% detection accuracy.
- **Whitening Masking is Critical**: Ablation studies show that removing the random XOR mask $\mathbf{h}_t$ causes severe drops once message length reaches $n \ge 64$. Mask whitening prevents Hamming weight skew from collapsing the available scaling budget.
- **Depth Saturation Profile**: While short messages ($n=16, 32$) saturate with $m=5 \sim 10$ layers, long messages benefit from deeper compounding, peaking at $m=20$ layers on LongForm QA.

## Highlights & Insights
- **Closed-Form Overflow Redistribution**: Prior unbiased frameworks struggled with multi-channel coloring because simplex probability clipping breaks symmetry; the derived overflow formula cancels truncation bias analytically without numerical optimization.
- **Model-Free Likelihood Decoding**: The detector needs neither base model access nor logits caching, recovering bit hypotheses solely through deterministic pseudo-random key regeneration and hit-rate normalization.
- **Composable Multi-Layer Expansion**: By chaining unbiased steps through sequential key derivations, the framework amplifies subtle statistical margins into strong detection signals without sacrificing quality.

## Limitations & Future Work
- **Performance Under Heavy Paraphrasing**: Under Dipper paraphrasing at 256 bits, accuracy drops to 54.90%, showing that long-message statistical bindings remain susceptible to massive syntax rewriting; integrating error-correcting codes (ECC) or semantic anchoring could bolster robustness.
- **Decoding Latency Overhead**: Sequentially scaling and normalizing over vocabulary subsets across $m=10 \sim 20$ layers incurs CPU/GPU memory access overhead, which would benefit from fused CUDA kernel optimization in production services.
- **Static Uniform Chunking**: Segments are evenly distributed regardless of token entropy; exploring entropy-aware variable-rate message allocation could further optimize capacity.

## Related Work & Insights
- **vs MPAC (Yoo et al., 2024)**: MPAC relies on position allocation with biased logit shifts, causing severe perplexity degradation; MC$^2$Mark is strictly distortion-free and yields higher detection accuracy.
- **vs BiMark (Feng et al., 2025)**: BiMark achieves distortion-free multi-bit watermarking via bit-flip reweighting, but its statistical signal collapses beyond 64 bits; MC$^2$Mark extends the viable payload range to 512 bits through multi-channel coloring.
- **vs MCmark (Chen et al., 2025)**: MCmark is restricted to zero-bit watermarking; MC$^2$Mark transforms its multi-channel principle into a full-fledged multi-bit carrier with whitening and sequential amplification.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical resolution of the trade-off between unbiased expectation and long-message multi-bit capacity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7 datasets, 3 LLM families, multiple payload scales, and severe adversarial perturbations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation, comprehensive proofs in the appendix, and well-structured algorithmic pseudo-code.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, high-capacity, distortion-free watermarking blueprint for commercial LLM governance and provenance tracking.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MC2Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion_free_multi_bit_watermarking_for_long_messages.md)
- [\[ICLR 2026\] PMark: Towards Robust and Distortion-free Semantic-level Watermarking with Channel Constraints](../../ICLR2026/llm_safety/pmark_towards_robust_and_distortion-free_semantic-level_watermarking_with_channe.md)
- [\[ACL 2026\] XMark: Reliable Multi-Bit Watermarking for LLM-Generated Texts](../../ACL2026/llm_safety/xmark_reliable_multi-bit_watermarking_for_llm-generated_texts.md)
- [\[NeurIPS 2026\] Do Reasoning LLMs Refuse What They Infer in Long Contexts?](https://en.papernotes.org/NeurIPS2026/llm_safety/do_reasoning_llms_refuse_what_they_infer_in_long_contexts/)
- [\[NeurIPS 2026\] Is Complex Training Necessary for Long-Tailed OOD Detection? A Re-think from Feature Geometry](https://en.papernotes.org/NeurIPS2026/llm_safety/is_complex_training_necessary_for_long_tailed_ood_detection_a_re_think_from_feat/)

</div>

<!-- RELATED:END -->
