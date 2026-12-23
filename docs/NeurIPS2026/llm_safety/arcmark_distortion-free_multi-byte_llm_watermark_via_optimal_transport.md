---
date: 2026-10-29
content_hash: 3a78c3ce884815f0
description: '[NeurIPS 2026][Safety][Large Language Model Watermark] By casting distortion-free
  LLM watermarking as channel coding with shared side information, ArcMark combines
  random linear codes on the unit circle with optimal transport to embed multi-byte
  payloads within hundreds of tokens while achieving theoretical channel capacity.'
tags:
- NeurIPS 2026
- Safety
- Large Language Model Watermark
- Multi-Byte Embedding
- Optimal Transport
- Channel Coding
- Distortion-Free Constraint
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport/) for clean math rendering, diagrams, and cross-venue search.

# ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport

**Conference**: NeurIPS 2026  
**arXiv**: [2602.07235](https://arxiv.org/abs/2602.07235)  
**OpenReview**: [https://openreview.net/forum?id=FoM8DBv8MZ](https://openreview.net/forum?id=FoM8DBv8MZ)  
**Area**: Safety  
**Keywords**: Large Language Model Watermark, Multi-Byte Embedding, Optimal Transport, Channel Coding, Distortion-Free Constraint  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport/](https://en.papernotes.org/NeurIPS2026/llm_safety/arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport/)  

## TL;DR
By casting distortion-free LLM watermarking as channel coding with shared side information, ArcMark combines random linear codes on the unit circle with optimal transport to embed multi-byte payloads within hundreds of tokens while achieving theoretical channel capacity.

## Background & Motivation
As large language models (LLMs) are widely deployed across high-impact domains, establishing reliable mechanisms to trace machine-generated text and mitigate misuse has become a pressing priority for regulatory compliance and AI accountability. While zero-bit watermarks (such as Red-Green partitioning and SynthID) provide statistical detection of whether a sequence was machine-generated, practical governance calls for multi-bit or multi-byte watermarking. Encoding rich metadata directly into generated text—such as unique user identifiers, precise model checkpoints, or even the generation prompt—substantially expands operational utility.

A primary requirement in contemporary watermarking is the distortion-free constraint: in expectation over shared side information (e.g., pseudorandom keys and context hashes), the sampling process must leave the model's next-token predictive distributions completely unaltered, thereby preserving generation quality. However, existing multi-bit distortion-free approaches largely generalize heuristics inherited from the zero-bit regime. Prior systems such as BiMark embed information on a per-token basis via multi-layer reweighting and majority voting. In this setup, bit errors remain largely independent across tokens; as the payload grows to several bytes, the probability of recovering the entire message intact collapses exponentially, restricting practical payloads to merely a handful of bits.

This bottleneck highlights a fundamental theoretical gap: what is the ultimate information-theoretic capacity for distortion-free watermarking per token, and how can a practical scheme approach it? This paper reframes the problem by formalizing distortion-free multi-bit watermarking as communication over a noisy channel with side information shared between transmitter and receiver, deriving the Shannon channel capacity. **Core Idea: Formulate distortion-free watermarking as a channel coding problem with side information, map messages onto the unit circle via random linear codes modulo an integer, and embed target angles using an optimal transport coupling that strictly preserves the underlying token distribution while achieving theoretical capacity.**

## Method

### Overall Architecture
ArcMark operates via three closely coordinated stages: message encoding, optimal transport token embedding, and minimum-distance global decoding. During encoding, a $k$-bit payload is projected into a scalar symbol modulo $p$ via a random linear code and mapped to a continuous angle on the unit circle combined with a shared pseudorandom key. During embedding, the watermarker sets up a discrete optimal transport problem that minimizes the expected angular distance between the permuted token angles and the target codeword angle subject to the distortion-free marginal distribution constraint, solved efficiently via the Sinkhorn algorithm to sample the output token. During decoding, the detector strips away the shared key rotation from the observed sequence and performs minimum-distance sequence decoding across all candidate messages to recover the full payload.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: k-bit Payload m<br/>& Context-Hashed Side Information S_t"] --> B["Random Linear Coding & Circular Phase Mapping<br/>m·G_t mod p combined with key shift yields target angle z_t"]
    B --> C["Optimal Transport Coupling & Sampling<br/>Sinkhorn solver minimizes angular distance under marginal constraint"]
    C --> D["Generated Output: Distortion-Free Token x_t"]
    D --> E["Phase Inverse Mapping & Side Information Stripping<br/>Invert token permutation & subtract key rotation"]
    E --> F["Minimum-Distance Global Channel Decoding<br/>Accumulate sequence angular metric and pick best candidate"]
    F --> G["Output: Accurately Reconstructed Multi-Byte Message m_hat"]
```

### Key Designs

**1. Random Linear Coding & Circular Phase Mapping: Joint Message Embedding on the Geometric Circle**
Prior schemes like BiMark allocate individual bits to individual tokens, where single-bit decoding errors cascade into complete message misattribution. To resolve this, ArcMark applies classical random linear channel coding. At each step $t$, a column vector of a random generator matrix $G_t \sim \text{uniform}(\mathcal{F}^k)$ over symbol field $\mathcal{F}=[0:p-1]$ projects the entire binary message $m \in \{0, 1\}^k$ into a scalar codeword symbol:
$$C_m(t) = m \cdot G_t \pmod p$$
To interface discrete algebraic symbols with the discrete vocabulary, ArcMark represents tokens, codeword symbols, and random keys as points on the unit circle. Incorporating a discrete shared uniform key $v_t \in [0:r-1]$ and a fixed angular offset $\phi$, the channel input angle is defined as:
$$z_t = \left(\frac{2\pi C_m(t)}{p} + \frac{2\pi v_t}{r} + \phi\right) \bmod 2\pi$$
This modulo circular formulation ensures that shifting by the uniform key $v_t$ distributes $z_t$ uniformly along the continuous circle, providing a smooth geometric substrate for satisfying the distortion-free marginal constraint.

**2. Optimal Transport Coupling & Sampling: Minimizing Angular Distortion under Marginal Equivalence**
Having established the target angle $z_t$, the watermarker must sample a token $X_t \in \mathcal{X}$ that remains as close as possible to $z_t$ in angular metric while strictly preserving the LLM's predictive distribution $Q_{X_t}$. ArcMark casts this trade-off as an optimal transport problem. Given a pseudorandom permutation of token indices $\Pi_t$ shared with the detector, each token index $i$ corresponds to angle $2\pi \Pi_t(i)/N$. Using the angular distance $d(\theta_1, \theta_2) = \min(|\theta_1-\theta_2|, 2\pi-|\theta_1-\theta_2|)$, the cost matrix entries are defined as:
$$C_{i, j}^{(t)} = d\left(\frac{2\pi \Pi_t(i)}{N}, \left(\frac{2\pi C_m(t)}{p} + \frac{2\pi j}{r} + \phi\right) \bmod 2\pi\right)$$
The optimal coupling is obtained by solving:
$$Q_{X_t, Z_t}^* = \arg\min_{Q_{X_t, Z_t}} \mathbb{E}\left[d\left(\frac{2\pi \Pi_t(X_t)}{N}, Z_t\right)\right] \quad \text{s.t. } \mathbb{E}_{Z_t}[Q_{X_t|Z_t}] = Q_{X_t}$$
Applying the entropy-regularized Sinkhorn algorithm, the watermarker extracts the conditioned distribution $Q_{X_t|Z_t=z_t}^*(X_t) = r \cdot Q_{X_t, Z_t}^*(X_t, z_t)$ and draws token $X_t$. Averaged over the shared side information, the marginal distribution equals $Q_{X_t}$ exactly, guaranteeing zero distortion.

**3. Minimum-Distance Global Channel Decoding: Robust Sequence Metric Integration**
At the receiving end, the detector reconstructs the shared side information $(\Pi_t, v_t)$ from the shared key and previous token context hashes. It estimates the received angle $\hat{z}_t = 2\pi \Pi_t(x_t)/N$ and removes the key offset to obtain the candidate codeword symbol angle $\hat{C}(t) = (\hat{z}_t - 2\pi v_t/r) \bmod 2\pi$. For every candidate message $m \in \mathcal{M} = \{0, 1\}^k$, the detector computes the corresponding ideal angular codeword sequence $C_m^{\text{ang}}(t) = 2\pi C_m(t)/p + \phi$ and computes the total accumulated distance over $n$ tokens:
$$D_m = \sum_{t=1}^n f\left(d(\hat{C}(t), C_m^{\text{ang}}(t))\right)$$
where $f(\cdot)$ is a non-decreasing scoring function (such as the identity $f(d)=d$ or negative log-likelihood). The decoded message is chosen via minimum distance: $\hat{M} = \arg\min_m D_m$. By aggregating geometric signals jointly across the full sequence, ArcMark eliminates per-token thresholding vulnerabilities and exhibits robust error-correction against localized edits.

**4. Shannon Watermarking Capacity & Proof of Capacity Achievement**
The authors define watermarking capacity under the distortion-free requirement as an information-theoretic optimization problem:
$$R_{\text{cap}} = \max_{P_W, x(w, q)} I(W; X) \quad \text{s.t. } \Pr(X=x \mid Q=q) = q(x)$$
For the symmetric binary distribution family $\mathcal{P}_2(\mathcal{X})$ (where next-token distributions place probability $1/2$ uniformly across two arbitrary tokens), the capacity simplifies to $R_{\text{cap}} = \log N + \sum_{t=1}^{N-1} \frac{t}{\binom{N}{2}} \log \frac{t}{\binom{N}{2}}$, approaching $\approx 0.2787\text{ bits/token}$ as $N \to \infty$. Theorem 4.3 demonstrates that with $p=r=N$, $\phi=\pi/(2N)$, and log-likelihood metric $f(d)=-\log(1-d/d_{\max})$, ArcMark achieves this Shannon capacity bound exactly, establishing an optimal theoretical foundation for multi-bit LLM watermarking.

## Key Experimental Results

### Main Results
ArcMark was evaluated on Llama3-8B, Qwen3-8B, and Mistral-7B across C4-RealNewslike prompts with payload sizes of 2 bytes (16 bits), 3 bytes (24 bits), and 4 bytes (32 bits), benchmarked against BiMark under both clean generation and French back-translation (BT) paraphrasing attacks.

Table 1: Message accuracy (%) on Llama3-8B for a 2-byte payload under clean generation and French BT attacks across sequence lengths (from original Table 3, 1000 trials, mean $\pm$ SEM)

| Tokens | No Attack: ArcMark | No Attack: BiMark | BT $r=0.1$: ArcMark | BT $r=0.1$: BiMark | BT $r=0.3$: ArcMark | BT $r=0.3$: BiMark |
|--------|--------------------|-------------------|---------------------|--------------------|---------------------|--------------------|
| 50     | **59.8 ± 1.6**     | 15.3 ± 1.1        | **37.7 ± 1.5**      | 10.1 ± 1.0         | **25.7 ± 1.4**      | 7.5 ± 0.8          |
| 100    | **90.3 ± 0.9**     | 53.0 ± 1.6        | **70.4 ± 1.4**      | 34.9 ± 1.5         | **50.7 ± 1.6**      | 25.5 ± 1.4         |
| 150    | **95.4 ± 0.7**     | 74.7 ± 1.4        | **83.9 ± 1.2**      | 56.0 ± 1.6         | **67.4 ± 1.5**      | 42.5 ± 1.6         |
| 200    | **97.0 ± 0.5**     | 85.6 ± 1.1        | **90.5 ± 0.9**      | 68.8 ± 1.5         | **79.8 ± 1.3**      | 57.0 ± 1.6         |
| 250    | **97.7 ± 0.5**     | 89.9 ± 1.0        | **94.1 ± 0.7**      | 79.8 ± 1.3         | **87.7 ± 1.0**      | 68.7 ± 1.5         |
| 300    | **97.6 ± 0.5**     | 94.2 ± 0.7        | **95.5 ± 0.7**      | 85.8 ± 1.1         | **90.4 ± 0.9**      | 77.1 ± 1.3         |

### Ablation Study & Text Quality
Text perplexity evaluations empirically corroborate the distortion-free property across diverse sequence lengths.

Table 2: Perplexity comparison on Qwen3-8B across 2-, 3-, and 4-byte payloads (from original Table 1; bold indicates closer to unwatermarked baseline)

| Tokens | Unwatermarked PPL | 2-byte: ArcMark | 2-byte: BiMark | 3-byte: ArcMark | 3-byte: BiMark | 4-byte: ArcMark | 4-byte: BiMark |
|--------|-------------------|-----------------|----------------|-----------------|----------------|-----------------|----------------|
| 50     | 4.661 ± 0.058     | **4.758 ± 0.058** | 4.967 ± 0.066  | **4.738 ± 0.057** | 4.976 ± 0.068  | **4.696 ± 0.080** | 4.965 ± 0.094  |
| 100    | 4.390 ± 0.046     | **4.453 ± 0.047** | 4.624 ± 0.051  | **4.437 ± 0.048** | 4.630 ± 0.053  | **4.438 ± 0.067** | 4.618 ± 0.074  |
| 200    | 4.142 ± 0.040     | **4.144 ± 0.041** | 4.345 ± 0.043  | **4.073 ± 0.042** | 4.308 ± 0.045  | **4.147 ± 0.060** | 4.393 ± 0.064  |
| 300    | 3.941 ± 0.037     | **3.878 ± 0.039** | 4.148 ± 0.042  | **3.821 ± 0.039** | 4.116 ± 0.043  | **3.887 ± 0.056** | 4.189 ± 0.059  |

Ablations on side information discrete resolution $r \in \{64, 256, 512\}$ showed overlapping message accuracy curves, confirming that $r=64$ achieves excellent decoding precision with minimal Sinkhorn computational complexity. On downstream benchmarks with 2-byte watermarks, ArcMark matched the unwatermarked baseline within statistical confidence intervals across SQuAD v2 extractive Q&A (F1 0.635 vs. 0.609 baseline), Python LCC code completion (Edit Similarity 0.585 vs. 0.594 baseline), and HumanEval pass@5 (0.797 vs. 0.785 baseline).

### Key Findings
- **Superior Multi-Byte Scaling**: While token-by-token voting in BiMark suffers exponential accuracy degradation as payload sizes increase to 3-4 bytes, ArcMark maintains high message recovery rates (>90% at 200-300 tokens) due to its global linear code structure.
- **Robustness Against Paraphrasing Attacks**: Under a severe 30% sentence back-translation attack ($r=0.3$), ArcMark consistently achieves higher message accuracy than unattacked BiMark across all tested architectures.
- **Strict Quality Preservation and Native Zero-Bit Capability**: Perplexity measurements tightly trace the original unwatermarked distribution, and simple thresholding on the minimum distance score achieves zero-bit detection rates exceeding 99% TPR at 1% FPR for sequences $\ge 150$ tokens.

## Highlights & Insights
- **Channel Coding Paradigm Shift**: Replaces ad-hoc token partitioning heuristics with a rigorous information-theoretic formulation of watermarking as communication over a channel with side information, providing achievable capacity limits.
- **Elegant Circular Optimal Transport Geometry**: By projecting symbols and keys onto the unit circle, the scheme resolves continuous-discrete alignment while the Sinkhorn-solved coupling satisfies the distortion-free marginal guarantee.
- **Sequence-Level Global Decoding**: Operating on accumulated distance metrics rather than isolated token classifications provides natural resilience against partial token substitution and editing.

## Limitations & Future Work
- **Stylized Distribution Assumptions in Theory**: The capacity-achieving proof relies on symmetric binary distributions; characterizing tight capacity bounds under realistic, non-uniform, low-entropy LLM distribution families remains an open challenge.
- **Optimal Transport Computational Overhead**: Solving a Sinkhorn OT instance at each autoregressive generation step introduces modest latency, which may require specialized kernel acceleration for high-throughput production serving.
- **Unexploited Feedback Channel**: Autoregressive generation inherently reveals prior channel outputs (sampled tokens) to the watermarker; integrating feedback into coding design could theoretically reduce required sequence lengths.

## Related Work & Insights
- **vs BiMark (Feng et al., 2025)**: BiMark applies multiple weak reweighting layers to embed one bit per token and aggregates independent bit votes; ArcMark embeds messages across the entire token sequence via random linear codes and optimal transport, significantly outperforming BiMark on multi-byte payloads.
- **vs MPAC (Yoo et al., 2024)**: MPAC relies on position allocation but fails to preserve next-token distribution in expectation, causing perplexity degradation; ArcMark maintains strict mathematical zero distortion.
- **vs HeavyWater / SimplexWater (Tsur et al., 2025)**: While both leverage optimal transport couplings, prior methods focus on zero-bit detection under low entropy; ArcMark extends optimal transport to circular modulo spaces to support high-rate multi-byte payloads.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first formal Shannon capacity for distortion-free watermarking and designs circular optimal transport embedding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across three LLM families, multiple payloads, paraphrasing attacks, perplexity, and downstream tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary theoretical clarity, seamlessly uniting information-theoretic derivations with practical algorithms.
- Value: ⭐⭐⭐⭐⭐ Sets a new standard for traceable, distortion-free AI watermarking and provable attribution.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MC2Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion_free_multi_bit_watermarking_for_long_messages.md)
- [\[NeurIPS 2026\] MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion-free_multi-bit_watermarking_for_long_messages.md)
- [\[NeurIPS 2026\] Brenier Meets Adversarial Training: Optimal Transport Geometry for Robust Learning](https://en.papernotes.org/NeurIPS2026/llm_safety/brenier_meets_adversarial_training_optimal_transport_geometry_for_robust_learnin/)
- [\[CVPR 2026\] Bypassing the Transport Plan: Dynamic Reweighting for Out-of-Distribution Detection with Optimal Transport](https://en.papernotes.org/CVPR2026/llm_safety/bypassing_the_transport_plan_dynamic_reweighting_for_out-of-distribution_detecti/)
- [\[ICML 2026\] Optimal Transport under Group Fairness Constraints](https://en.papernotes.org/ICML2026/llm_safety/optimal_transport_under_group_fairness_constraints/)

</div>

<!-- RELATED:END -->
