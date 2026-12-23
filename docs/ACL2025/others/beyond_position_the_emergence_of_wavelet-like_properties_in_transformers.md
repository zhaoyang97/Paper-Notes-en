---
title: >-
  [Paper Note] Beyond Position: the emergence of wavelet-like properties in Transformers
description: >-
  [ACL2025][RoPE] Through frequency analysis and wavelet decomposition, this work reveals that attention heads in Transformer models using RoPE positional encodings spontaneously develop wavelet-like multi-resolution processing properties to compensate for the inherent trade-off between positional precision and frequency resolution in RoPE.
tags:
  - "ACL2025"
  - "RoPE"
  - "wavelet transform"
  - "positional encoding"
  - "multi-resolution"
  - "uncertainty principle"
  - "attention head"
date: 2026-05-08
content_hash: 54bb78fae255bbdb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ACL2025/others/beyond_position_the_emergence_of_wavelet-like_properties_in_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ACL2025/others/beyond_position_the_emergence_of_wavelet-like_properties_in_transformers/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Position: the emergence of wavelet-like properties in Transformers

**Conference**: ACL2025  
**arXiv**: [2410.18067](https://arxiv.org/abs/2410.18067)  
**Code**: -  
**Area**: Others (Transformer Analysis)  
**Keywords**: RoPE, wavelet transform, positional encoding, multi-resolution, uncertainty principle, attention head  
**Web**: [https://en.papernotes.org/ACL2025/others/beyond_position_the_emergence_of_wavelet-like_properties_in_transformers/](https://en.papernotes.org/ACL2025/others/beyond_position_the_emergence_of_wavelet-like_properties_in_transformers/)  

## TL;DR

Through frequency analysis and wavelet decomposition, this work reveals that attention heads in Transformer models using RoPE positional encodings spontaneously develop wavelet-like multi-resolution processing properties to compensate for the inherent trade-off between positional precision and frequency resolution in RoPE.

## Background & Motivation

Positional encoding is a fundamental component of the Transformer architecture, enabling inherently permutation-invariant models to capture sequential information. RoPE (Rotary Position Embeddings) embeds relative positional information into embeddings via rotary transformations and has achieved great success in practice, being widely adopted by mainstream models such as LLaMA, Mistral, and Qwen.

However, theoretical analysis (Barbero et al., 2024) reveals inherent limitations of RoPE: since it is based on sinusoidal functions with fixed frequencies, there exists a trade-off between positional precision and frequency resolution, resembling the Heisenberg uncertainty principle. Specifically:
- Larger rotation angles $\theta$ provide precise positional information, but rapid rotation periods confuse long-range relationships.
- Smaller rotation angles $\theta$ capture long-range patterns better, but blur local positions.

This creates a paradox: **Why do models with these theoretical deficiencies perform so exceptionally well in practice?**

The authors hypothesize that the answer lies in the models equipped with RoPE learning to compensate for these limitations by developing emergent, wavelet-like processing strategies.

## Method

### Overall Analysis Framework

This work constructs a comprehensive frequency-wavelet-information theory analysis framework to characterize the emergent properties of attention heads.

### 1. Frequency Analysis

For the attention distribution $a_h(t)$ of each attention head $h$, the Power Spectral Density (PSD) is calculated as:

$$P_h(\omega) = |\mathcal{F}\{a_h(t)\}|^2$$

The frequency domain is divided into three bands:
- **Low frequency** ($0\text{-}0.25 \omega_N$): captures global context.
- **Medium frequency** ($0.25\text{-}0.75 \omega_N$): intermediate-scale information.
- **High frequency** ($0.75\text{-}\omega_N$): fine-grained local details.

Frequency selectivity $S(h)$ is defined to measure the focus of each head on specific frequencies.

### 2. Wavelet Analysis

A Daubechies-2 (db2) wavelet is used to perform multi-scale decomposition of the attention patterns:

$$W_h(s, \tau) = \int a_h(t) \psi_{s,\tau}(t) dt$$

The wavelet transform provides a joint time-frequency (position-frequency) representation, compensating for the lack of spatial localization in pure frequency analysis. Wavelet entropy is computed at each scale to measure the distribution of attention energy across various scales and positions.

### 3. Uncertainty Analysis

Two types of entropy are calculated to verify the uncertainty principle:
- **Positional entropy** $H_p(h)$: the uniformity of the attention distribution across token positions.
- **Spectral entropy** $H_s(h)$: the entropy of the normalized power spectrum.

The trade-off is quantified using the position-spectrum correlation $\rho(h)$:

$$\rho(h) = \frac{\text{Cov}(H_p(h), H_s(h))}{\sigma_{H_p} \sigma_{H_s}}$$

A $\rho$ value close to $-1$ indicates a strong trade-off between positional and spectral precision, while a value close to $+1$ indicates successful integration of both.

### 4. Scale Invariance Testing

Variants are generated by scaling sequences ($\alpha \in \{0.5, 0.25\}$), and the scale sensitivity of wavelet coefficients is calculated as:

$$S_h(\alpha) = 1 - \cos(W_h(x), W_h(x_\alpha))$$

A low $S_h(\alpha)$ indicates that the positional representation remains stable when sequence length changes.

### 5. Frame Completeness Verification

The reconstruction error $\epsilon$ is calculated via the inverse wavelet transform to verify whether the learned representations form a stable frame structure.

## Key Experimental Results

### Experimental Setup

- **Models**: Gemma 2 (2B), Pythia (2.8B/12B), LLaMA-3.2 (1B), Mistral (7B), Qwen 2.5 (0.5B/5B)
- **Data**: 500 Wikipedia sequences with various lengths
- **Hardware**: A100/L4/T4 GPUs

### Key Findings

**Finding 1: Emergence of Multi-Resolution Processing**

Attention heads spontaneously differentiate into local and global processors. Frequency analysis reveals consistent hierarchical frequency responses:
- Low-frequency components account for 60-80% of the spectral energy (contextual backbone).
- Medium frequencies contribute a stable 15-25%.
- High frequencies process fine-grained details, accounting for 5-15%.

As information propagates across layers, the dominance of low frequencies gradually decreases while the influence of medium-to-high frequency components increases, resembling the adaptive refinement process of wavelet analysis.

**Finding 2: Scale Invariance**

| Model | Scale Sensitivity (0.5x) | Scale Sensitivity (0.25x) | Position-Spectrum Correlation ρ | Reconstruction Error |
|------|----------|----------|------|------|
| Qwen 2.5 (0.5B) | 0.058 | 0.100 | -0.438 | 1.26e-07 |
| LLaMA 3.2 (1B) | 0.038 | 0.089 | -0.510 | 1.28e-07 |
| Mistral (7B) | 0.030 | 0.074 | -0.421 | 1.41e-07 |
| Pythia (2.8B) | 0.082 | 0.121 | -0.737 | 1.16e-07 |

Models with RoPE show extremely low scale sensitivity (only 0.030 for Mistral), and the error approximately doubles from 0.5x to 0.25x, conforming to the power-law scaling behavior predicted by wavelet theory.

**Finding 3: Statistical Confirmation of the Uncertainty Principle**

All analyzed models exhibit a consistent negative position-spectrum correlation $\rho$, directly confirming that the models implicitly learn and adhere to the Heisenberg-Gabor uncertainty principle. Two types of strategies emerge:
- **Mistral 7B**: High-variance specialization strategy ($\mu=0.804$, $\sigma=0.414$), where attention heads are highly differentiated.
- **Pythia 2.8B**: Low-variance uniform strategy ($\mu=0.174$), which is in a "transitional exploration phase".

**Finding 4: Training Evolutionary Trajectory**

Analyzing Pythia checkpoints at different training stages (steps 0 to 143000) reveals three distinct phases:
1. **Initial Phase** (steps 0-128): High frequency selectivity (~0.76), low spectral entropy (~2.29), and undifferentiated heads.
2. **Exploration Phase** (steps 512-1000): Frequency selectivity drops to its lowest (0.230), spectral entropy rises to its highest (3.522), and the model actively explores.
3. **Specialization Phase** (steps 5000+): Spectral entropy gradually decreases, frequency selectivity recovers, and the model refines and solidifies its representation.

### Ablation Study (Comparison of Positional Encodings)

| Model | PE Type | Scale Sensitivity (0.5x) | Frequency Selectivity | Spectral Entropy | ρ |
|------|---------|----------|---------|------|-----|
| LLaMA-3.2 | RoPE | **0.038** | 0.728 | 2.425 | -0.502 |
| flan-t5 | T5 (Relative Bias) | 0.627 | 0.704 | 2.696 | -0.790 |
| BERT | Absolute PE | 0.507 | 0.743 | 2.449 | -0.606 |
| GPT-2 | No Explicit PE | 0.141 | 0.514 | 2.868 | -0.672 |

**Unique Advantage of RoPE**: The scale sensitivity is significantly lower than that of other schemes. The explicit encodings of T5 and BERT are overly rigid. Although GPT-2 achieves moderate scale invariance without explicit PE, it does so through spectral diffusion (high entropy and low selectivity), lacking the precision of RoPE.

## Highlights & Insights

1. **Profound Analogy from a Signal Processing Perspective**: Analogizing attention heads to wavelet basis functions and multi-head attention to wavelet frames, offering a fresh perspective on understanding the internal mechanisms of Transformers.
2. **Emergent Rather Than Prepared Design**: Wavelet-like properties are not handcrafted but spontaneously emerge during training—an optimal strategy developed by the model to overcome the theoretical limitations of RoPE.
3. **Unique Role of RoPE**: This is the first work to experimentally demonstrate the uniqueness of RoPE in catalyzing multi-resolution strategies.
4. **Phase Transition in Training Dynamics**: The discovery of a clear transition from "exploration" to "specialization" during training, resembling phase transitions in physical systems.
5. **Extremely Low Reconstruction Error** ($\sim 10^{-7}$), validating the applicability of the wavelet analysis framework to attention patterns.

## Limitations & Future Work

1. **Inference-Time Analysis**: The analysis is mainly conducted during inference after training is complete, lacking continuous fine-grained tracking throughout the training process.
2. **Limited Model Scope**: The analysis is restricted to open-source English text models. Its applicability to other modalities (e.g., vision, audio) or multilingual settings remains uncertain.
3. **Causality Yet to Be Clarified**: Although a correlation between wavelet-like properties and RoPE is observed, the specific causal mechanism (why RoPE catalyzes this emergence) lacks rigorous proof.
4. **Limited Direct Guidance for Practice**: While potential directions such as pre-initializing heads as wavelet bases or frequency-based pruning are proposed, they lack experimental verification.

## Related Work & Insights

- **Positional Encoding Series**: Sinusoidal PE (Vaswani, 2017), ALiBi (Press et al., 2021), T5 Relative PE (Raffel et al., 2020), RoPE (Su et al., 2024)
- **Network Analysis from a Signal Processing Perspective**: Higher harmonics of activation functions (Selesnick and Burrus, 1998), Information Bottleneck Theory (Tishby and Zaslavsky, 2015)
- **Theoretical Analysis of RoPE**: Barbero et al. (2024) on the theoretical limitations of RoPE rotational encoding

## Rating

⭐⭐⭐⭐ (4/5)

A highly original analytical work that elegantly combines signal processing theory with Transformer mechanistic analysis. The experiments cover a wide range of model scales and architectures, with a well-designed ablation study comparing positional encoding schemes. However, the work leans heavily toward analysis, and its practical guidance for model design and training remains to be further explored.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Online Sparsification of Bipartite-Like Clusters in Graphs](../../ICML2025/others/online_sparsification_of_bipartite-like_clusters_in_graphs.md)
- [\[ACL 2025\] Implicit Reasoning in Transformers is Reasoning through Shortcuts](implicit_reasoning_in_transformers_is_reasoning_through_shortcuts.md)
- [\[NeurIPS 2025\] Out-of-distribution Generalisation is Hard: Evidence from ARC-like Tasks](../../NeurIPS2025/others/out-of-distribution_generalisation_is_hard_evidence_from_arc-like_tasks.md)
- [\[NeurIPS 2025\] Brain-Like Processing Pathways Form in Models With Heterogeneous Experts](../../NeurIPS2025/others/brain-like_processing_pathways_form_in_models_with_heterogeneous_experts.md)
- [\[ACL 2025\] Enhancing Transformers for Generalizable First-Order Logical Entailment](enhancing_fol_entailment.md)

</div>

<!-- RELATED:END -->
