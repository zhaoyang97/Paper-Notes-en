---
date: 2026-10-28
content_hash: 9afb8a8609faf70b
description: '[NeurIPS 2026][Interpretability][Sparse Autoencoders] Through synthetic
  experiments with known ground truth and three randomized frozen baselines (Frozen/Soft-Frozen
  Decoder and Frozen Encoder), this paper demonstrates that SAEs recover only 9% of
  true features despite 71% explained variance, and fully-trained SAEs barely outperform
  random frozen baselines in interpretability, sparse probing, and causal editing.'
tags:
- NeurIPS 2026
- Interpretability
- Sparse Autoencoders
- Mechanistic Interpretability
- Random Baselines
- Lazy Training Dynamics
- Feature Recovery
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/) for clean math rendering, diagrams, and cross-venue search.

# Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?

**Conference**: NeurIPS 2026  
**arXiv**: [2602.14111](https://arxiv.org/abs/2602.14111)  
**OpenReview**: [https://openreview.net/forum?id=nWEGPx5sz8](https://openreview.net/forum?id=nWEGPx5sz8)  
**Area**: Interpretability  
**Keywords**: Sparse Autoencoders, Mechanistic Interpretability, Random Baselines, Lazy Training Dynamics, Feature Recovery  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/](https://en.papernotes.org/NeurIPS2026/interpretability/sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/)  

## TL;DR
Through synthetic experiments with known ground truth and three randomized frozen baselines (Frozen/Soft-Frozen Decoder and Frozen Encoder), this paper demonstrates that SAEs recover only 9% of true features despite 71% explained variance, and fully-trained SAEs barely outperform random frozen baselines in interpretability, sparse probing, and causal editing.

## Background & Motivation
Mechanistic interpretability aims to reverse-engineer neural network representations to ensure safety, alignment, and reliable reasoning. A central challenge in modern transformer architectures is polysemanticity, where individual neurons activate for multiple unrelated semantic concepts. Grounded in the superposition hypothesis, sparse autoencoders (SAEs) have become the premier tool for dictionary learning, scaling to models like GPT-4 and Gemma-2. SAEs seek to decompose dense, tangled activations into overcomplete, sparse linear combinations of monosemantic feature vectors. However, an accumulating body of negative results on downstream applications—such as steering failures, feature absorption, and poor out-of-distribution generalization—casts serious doubt on whether SAEs genuinely recover the underlying computational primitives of language models.

Evaluating SAEs on real language models is fundamentally ill-posed because internal neural representations lack ground truth. Researchers have consequently relied on four established proxy metrics: reconstruction fidelity (explained variance), automated LLM-based interpretability scores (AutoInterp), sparse linear probing accuracy, and causal representation editing (RAVEL). The pervasive consensus has been that strong reconstruction coupled with human-interpretable activation clusters proves that SAEs uncover genuine model mechanisms, rather than merely fitting statistical artifacts within high-dimensional activation spaces.

This work confronts this foundational assumption by conducting two rigorous sanity checks. First, it measures feature recovery in a controlled synthetic setting where the generative ground-truth dictionary is explicitly known. Second, it establishes null-hypothesis baselines on real LLM activations where critical SAE components are frozen at random initialization. If a fully-trained SAE fails to substantially outperform a network with random, unlearned parameters across standard benchmarks, then existing evaluation paradigms fail to validate genuine feature learning. **Core idea: by combining an overcomplete synthetic ground-truth benchmark with three randomized frozen null baselines (Frozen Decoder, Soft-Frozen Decoder, and Frozen Encoder), the paper demonstrates that SAE reconstruction fidelity is fundamentally decoupled from true feature discovery, and standard interpretability and causal editing metrics can be closely matched by unlearned random vectors.**

## Method

### Overall Architecture
The proposed diagnostic methodology operates across two complementary evaluation regimes: synthetic feature recovery under controlled data generation, and null-hypothesis baseline auditing on real LLM residual streams. In the synthetic setup, the goal is to evaluate whether high explained variance translates to geometric alignment with true generative vectors. In the real activation setup, encoder or decoder parameters are locked to random or geometrically bounded states, creating models that perform zero feature direction learning.

The overall diagnostic pipeline is illustrated below, mapping the end-to-end flow from data ingestion to frozen baseline construction and four-dimensional empirical validation:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Source<br/>(Synthetic Activations / LLM Residual Streams)"] --> D1["Synthetic Ground-Truth Recovery<br/>Overcomplete Dictionary & Heavy-Tailed Regimes"]
    D1 --> D2["Frozen Random Decoder & Lazy Training Bounds<br/>Fixed Random Directions & Spherical Cap Limits"]
    D2 --> D3["Frozen Encoder Activation Patterns<br/>Predetermined Projections & Learned Thresholds"]
    D3 --> Out["Downstream Evaluation Suite<br/>(Explained Variance / AutoInterp / Probing / RAVEL Editing)"]
```

### Key Designs

**1. Synthetic Ground-Truth Recovery: Decoupling Reconstruction from Dictionary Discovery**

Prior synthetic evaluations often utilized small expansion factors ($k \approx 2$), which trivialize dictionary recovery and fail to represent realistic overcomplete regimes ($k \in [32, 256]$). This benchmark establishes an overcomplete synthetic setup with dimension $n=100$ and expansion factor $k=32$, yielding an overcomplete ground-truth dictionary of $m=3200$ unit vectors $\{\mathbf{f}_i\}_{i=1}^m \subset S^{n-1}$. Synthetic activations are generated as sparse linear combinations:
$$\mathbf{x} = \sum_{i=1}^{3200} b_i \cdot c_i \cdot \mathbf{f}_i$$
where coefficient scales follow a log-normal distribution $c_i \sim \text{Log-Normal}(0, 0.25)$ and activation gates follow $b_i \sim \text{Bernoulli}(p_i)$. To simulate the long-tailed feature frequency characteristic of real language models, two regimes are tested: a Constant Probability model ($p_i=0.00625$) and a Variable Heavy-Tailed model ($p_i \sim \text{Log-Uniform}(10^{-5.5}, 10^{-1.2})$), both maintaining an expected sparsity of $L_0=20$. Feature recovery is quantified via maximum cosine similarity:
$$\text{Recovery}(\mathbf{f}_i) = \max_j \frac{\langle \mathbf{f}_i, \mathbf{W}^{\text{dec}}_j \rangle}{\|\mathbf{f}_i\|_2 \cdot \|\mathbf{W}^{\text{dec}}_j\|_2}$$
This design directly reveals that minimizing standard reconstruction loss $\mathcal{L}_{MSE} + \lambda \|\mathbf{z}\|_1$ causes the autoencoder to exploit high-variance principal components or exclusively fit rare high-frequency features, completely missing the broader generative dictionary.

**2. Frozen Random Decoder & Lazy Training Bounds: Quantifying the Geometric Improbability of Learned Directions**

To assess whether learned decoder directions reflect real model mechanisms, two decoder baselines are formulated: Frozen Decoder (decoder weight matrix $\mathbf{W}^{\text{dec}}$ initialized randomly and completely frozen throughout training) and Soft-Frozen Decoder (decoder directions constrained via norm projection to maintain a cosine similarity $\tau \ge 0.8$ with initial random directions). The Soft-Frozen baseline directly evaluates the lazy training hypothesis: whether SAE optimization merely performs vanishingly small directional adjustments from initialization without discovering structurally novel semantic bases.

High-dimensional spherical measure concentration analysis proves that the subset of unit vectors expressible by decoder vectors constrained within spherical caps of angle $\tau$ is $X := \{\mathbf{x} \in S^{n-1} \mid \exists i \in [m], \langle \mathbf{x}, \widehat{\mathbf{W}}^{\text{dec}}_i \rangle \ge \tau\}$. For any arbitrary ground-truth semantic feature direction $\mathbf{Y}$, the probability of falling within $X$ satisfies:
$$P(\mathbf{Y} \in X) \le m \cdot \exp\left(-\frac{n\tau^2}{2}\right)$$
For Gemma-2-2B layer 12 parameters ($n=2304, m=73728, \tau=0.8$), this upper bound yields $P(\mathbf{Y} \in X) \le 4.67 \times 10^{-316}$. Hence, the Soft-Frozen Decoder is mathematically precluded from aligning with semantic features by random chance. Matching fully-trained models under this constraint establishes that high proxy metric scores do not require discovering true feature directions.

**3. Frozen Encoder Activation Patterns: Isolating Context Selectivity from Parameter Optimization**

The Frozen Encoder baseline locks the encoder weight matrix $\mathbf{W}^{\text{enc}}$ to random initialization, restricting training entirely to biases, threshold gates, and the decoder matrix $\mathbf{W}^{\text{dec}}$. Under this configuration, the activation pattern of each latent—i.e., the specific context tokens that trigger activation—is entirely predetermined at initialization by random hyperplanes. Evaluating this baseline on automated interpretability (AutoInterp) and sparse probing isolates how much semantic coherence originates from learned feature alignment versus random projections intersecting clustered data distributions in high-dimensional token spaces.

### Loss & Training
Evaluations cover BatchTopK, JumpReLU, and standard ReLU architectures. Models are trained on residual stream activations from Gemma-2-2B (layers 12 and 19) and Llama-3-8B (layer 16) across 500 million tokens from OpenWebText with context length 512. Training uses AdamW with learning rate $2 \times 10^{-4}$ and batch size 4098. Sparsity sweeps evaluate $L_0 \in \{80, 115, 160, 225, 320\}$. Initializations compare isotropic unit sphere sampling (iso) against covariance-matched Gaussian sampling (cov) derived from empirical activations.

## Key Experimental Results

### Main Results
The primary benchmark compares fully-trained SAEs against the frozen random baselines on Gemma-2-2B layer 12 residual stream activations at expansion factor $k=32$ (73,728 latents) and sparsity $L_0 = 160$. Metrics include Explained Variance (EV), Single-Latent Sparse Probing (Top-1), Multi-Latent Sparse Probing (Top-5), and RAVEL Causal Disentanglement.

| Architecture / Variant | Init Scheme | Explained Variance (EV) ↑ | Sparse Probing (Top-1) ↑ | Sparse Probing (Top-5) ↑ | Causal Editing (RAVEL) ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|
| **BatchTopK (Fully-Trained)** | iso | **0.852 ± 0.001** | **0.721 ± 0.026** | **0.849 ± 0.025** | 0.720 ± 0.049 |
| BatchTopK (Soft-Frozen Decoder) | iso | 0.785 ± 0.001 | 0.659 ± 0.035 | 0.723 ± 0.031 | **0.728 ± 0.038** |
| BatchTopK (Frozen Decoder) | cov | 0.570 ± 0.004 | 0.692 ± 0.014 | 0.797 ± 0.014 | 0.554 ± 0.028 |
| BatchTopK (Frozen Encoder) | iso | 0.475 ± 0.004 | 0.638 ± 0.013 | 0.731 ± 0.013 | 0.641 ± 0.027 |
| *Δ (Best Frozen vs Fully-Trained)* | - | *-7.8%* | *-4.0%* | *-6.0%* | **+1.0%** |
| **JumpReLU (Fully-Trained)** | iso | **0.852 ± 0.001** | **0.704 ± 0.031** | **0.843 ± 0.027** | 0.722 ± 0.046 |
| JumpReLU (Soft-Frozen Decoder) | iso | 0.789 ± 0.000 | 0.672 ± 0.036 | 0.735 ± 0.036 | **0.739 ± 0.038** |
| JumpReLU (Frozen Decoder) | cov | 0.578 ± 0.003 | 0.694 ± 0.015 | 0.790 ± 0.011 | 0.551 ± 0.030 |
| JumpReLU (Frozen Encoder) | iso | 0.609 ± 0.003 | 0.635 ± 0.010 | 0.747 ± 0.012 | 0.623 ± 0.024 |
| *Δ (Best Frozen vs Fully-Trained)* | - | *-7.3%* | *-0.2%* | *-6.2%* | **+2.3%** |

### Ablation Study
The table below contrasts synthetic ground-truth recovery results against scale ablations on Llama-3-8B (Layer 16, expansion factor 32, 131,072 latents, $L_0=160$):

| Setup / Model Configuration | Architecture / Baseline | Explained Variance (EV) | Feature Recovery / Probing | Empirical Phenomenon |
|:---|:---|:---:|:---:|:---|
| **Synthetic (Constant Prob)** | BatchTopK SAE | 0.67 | 0.09% (3/3200) | Complete failure to recover ground-truth features |
| **Synthetic (Constant Prob)** | JumpReLU SAE | 0.67 | 0.09% (3/3200) | High EV coexists with zero feature discovery |
| **Synthetic (Variable Prob)** | BatchTopK SAE | 0.71 | 9.28% (297/3200) | Recovers only highest-frequency components; >90% missed |
| **Synthetic (Variable Prob)** | JumpReLU SAE | 0.71 | 7.03% (225/3200) | Severe bias towards dominant data variance directions |
| **Llama-3-8B (Layer 16)** | BatchTopK (Fully-Trained) | 0.805 ± 0.000 | 0.766 ± 0.039 (Top-1) | Standard baseline performance on 8B model |
| **Llama-3-8B (Layer 16)** | Soft-Frozen Decoder | 0.699 ± 0.000 | 0.752 ± 0.046 (Top-1) | Top-1 probing accuracy within 1.9% of full training |
| **Llama-3-8B (Layer 16)** | Frozen Encoder (iso) | 0.424 ± 0.001 | 0.713 ± 0.010 (Top-1) | Unlearned random encoder substantially outperforms chance |

### Key Findings
- **The Reconstruction Mirage**: High explained variance (0.67–0.71) in synthetic setups yields negligible feature recovery (<10% in heavy-tailed, 0.09% in uniform). Minimizing $L_2$ reconstruction error provides no guarantee of discovering true generative atoms.
- **Spurious Emergence of Monosemanticity**: Evaluated with GPT-4o-mini, the Soft-Frozen Decoder achieves an AutoInterp accuracy of 0.88 (matching the fully-trained model's 0.90). Even Frozen Encoder latents exhibit clear monosemantic concepts (e.g., words expressing kindness, deadline indicators) with ~30% scoring above 0.70, showing that perceived interpretability naturally emerges from random projections on language data.
- **Random Spatial Coverage Explains Causal Editing**: In RAVEL factual interventions, Soft-Frozen Decoder variants match or exceed fully-trained SAEs (0.728 vs 0.720 in BatchTopK; 0.739 vs 0.722 in JumpReLU). Causal controllability stems from dense dictionary coverage of the vector space rather than learned semantic discovery.

## Highlights & Insights
- **Introduction of Essential Null-Hypothesis Baselines**: Establishes Frozen and Soft-Frozen controls that incur zero extra computational overhead, providing indispensable sanity checks for future mechanistic interpretability research.
- **Mathematical Refutation of Chance Semantic Alignment**: Leveraging spherical cap concentration bounds ($P < 10^{-316}$), the paper rigorously disproves that Soft-Frozen baselines succeed by accidentally initializing close to true model features.
- **Exposing Evaluation Metric Blind Spots**: Demonstrates that high EV, high AutoInterp scores, and single-vector causal interventions can be trivially spoofed by unlearned random projections, demanding fundamentally new training objectives.

## Limitations & Future Work
- **Independence Assumption in Synthetic Regimes**: The synthetic setup models generative features as statistically independent, whereas true transformer activations exhibit intricate non-linear dependencies (though SAE failure in simple independent settings indicates performance would not improve with dependencies).
- **Architectural Scope**: The analysis focuses on standard residual-stream SAEs (ReLU, JumpReLU, BatchTopK); extending random baseline checks to transcoders, crosscoders, and attention-head specific variants remains open work.
- **Multi-Latent Degradation**: In Top-5 joint sparse probing, frozen baselines exhibit a 6–10% drop relative to fully-trained SAEs, indicating that learned representations maintain a modest advantage in synthesizing distributed, multi-feature concepts.

## Related Work & Insights
- **vs. Monosemantic Dictionary Learning (Bricken et al., 2023; Templeton et al., 2024)**: Founded modern SAE interpretability using EV and AutoInterp; this paper reveals that their primary validation metrics can be satisfied by random frozen dictionaries.
- **vs. SAEBench (Karvonen et al., 2025)**: Established standard downstream benchmarks; this work uses SAEBench infrastructure to expose critical failure modes in single-latent probing and causal evaluation.
- **vs. Downstream Negative Findings (Wu et al., 2025; Chanin et al., 2025)**: Prior work documented downstream steering limitations and feature hedging; this work uncovers the mathematical root cause by demonstrating lazy training dynamics and synthetic recovery collapse.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates indispensable random frozen baselines and provides rigorous spherical cap measure proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation spanning synthetic ground-truth, 3 SAE architectures, 2 LLMs (Gemma-2, Llama-3), and CLIP vision models.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, mathematically precise, and compellingly argued.
- Value: ⭐⭐⭐⭐⭐ Essential sanity check that establishes a new rigor standard for mechanistic interpretability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Do Sparse Autoencoders Learn Meaningful Concept Hierarchies?](https://en.papernotes.org/NeurIPS2026/interpretability/do_sparse_autoencoders_learn_meaningful_concept_hierarchies/)
- [\[ICML 2025\] Evaluating Neuron Explanations: A Unified Framework with Sanity Checks](../../ICML2025/interpretability/evaluating_neuron_explanations_a_unified_framework_with_sanity_checks.md)
- [\[ICML 2025\] Do Sparse Autoencoders Generalize? A Case Study of Answerability](../../ICML2025/interpretability/do_sparse_autoencoders_generalize_a_case_study_of_answerability.md)
- [\[ICLR 2026\] Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](../../ICLR2026/interpretability/automated_interpretability_metrics_do_not_distinguish_trained_and_random_transfo.md)
- [\[ICML 2026\] Ensembling Sparse Autoencoders](../../ICML2026/interpretability/ensembling_sparse_autoencoders.md)

</div>

<!-- RELATED:END -->
