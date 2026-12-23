---
title: >-
  [Paper Note] Training Optimal Large Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Scaling Law] Introduces Quokka, the first large-scale scaling law for diffusion language models covering both compute-constrained and data-constrained regimes with key architectural insights.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Diffusion Language Models
  - Scaling Law
  - Masked Diffusion
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/training_optimal_large_diffusion_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/training_optimal_large_diffusion_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Training Optimal Large Diffusion Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.03280](https://arxiv.org/abs/2510.03280)  
**OpenReview**: [https://openreview.net/forum?id=VV80K0h5rJ](https://openreview.net/forum?id=VV80K0h5rJ)  
**Area**: LLM (Other)  
**Keywords**: diffusion language models, scaling law, compute-optimal, data-constrained, masked diffusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/training_optimal_large_diffusion_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/training_optimal_large_diffusion_language_models/)  

## TL;DR
Introduces Quokka, the first comprehensive scaling law for diffusion language models across compute-constrained and data-constrained regimes, revealing that diffusion models are 2–5x more data-hungry than autoregressive models at equivalent FLOPs and modeling the U-shaped overfitting validation loss surface.

## Background & Motivation
With recent breakthroughs in discrete diffusion for text generation, diffusion language models (DLMs)—exemplified by open-source systems like LLaDA as well as commercial models like Gemini Diffusion and Mercury—have emerged as compelling alternatives to autoregressive (AR) architectures. Owing to their bidirectional self-attention and flexible any-order denoising dynamics, DLMs excel at non-causal dependencies and iterative refinement, which are essential for code synthesis, mathematical derivations, and massively parallel multi-token decoding. Furthermore, under repetitive exposure and data-scarce settings, DLMs have demonstrated remarkable data learning capacity without premature degradation. However, principled recipes and foundational knowledge for pretraining billion-scale DLMs from scratch have remained virtually non-existent, leaving practitioners to rely on empirical guesswork or the direct transplantation of autoregressive scaling heuristics.

The core tension lies in the fundamental resource tradeoffs that govern pretraining. Under a fixed compute budget, practitioners must balance model capacity against training volume. Concurrently, in the face of the impending web-scale text depletion (the "token crisis"), practitioners need to know precisely when multi-epoch repetition triggers catastrophic overfitting and how to jointly optimize model parameters and training epochs given a bounded unique corpus. Seminal autoregressive benchmarks like the Chinchilla scaling law assume unbounded single-epoch streams, while existing data-constrained formulations assume monotonically decreasing loss and fail to capture empirical overfitting curves. These limitations render prior AR scaling laws inadequate for discrete diffusion, where inputs undergo stochastic degradation during training.

To resolve these open questions, this paper establishes Quokka, the first large-scale, systematic scaling law framework tailored specifically to DLMs. Spanning models from 7M to 11B parameters and dataset budgets up to 260B tokens across over 23,000 empirical runs, the authors map the loss landscapes under both computational and data constraints. **Core idea: formulate the Quokka scaling law for diffusion language models across compute-optimal and data-constrained regimes, demonstrating that DLMs require 2–5x more training tokens than AR models under equivalent FLOPs, and establishing a parametric U-shaped validation loss formulation that accurately predicts overfitting thresholds.**

## Method

### Overall Architecture
Quokka establishes an end-to-end blueprint for training compute- and data-optimal DLMs by addressing macroscopic resource allocation alongside microscopic architectural and optimization design choices. The methodology comprises four sequential phases: First, it traces the compute-constrained efficient frontier using IsoFLOPs profiles and parametric risk decomposition under single-epoch regimes; second, it fits a parametric U-shaped validation loss surface that explicitly balances effective token acquisition against overfitting penalties under multi-epoch constraints; third, it conducts rigorous ablations across state transition kernels and noise schedules; and finally, it evaluates the cross-architecture transferability of batch sizes, learning rates, and weight decay from AR models to DLMs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training Budget Inputs<br/>Fixed compute C or unique corpus U_D"] --> B["Compute-Constrained Scaling Analysis<br/>IsoFLOPs parabolic minima + parametric risk fit"]
    B --> C["Data-Constrained U-Shape Modeling<br/>Learning gain multiplier + exponential overfitting penalty"]
    C --> D["Modeling Design Ablations<br/>Absorbing mask kernel vs uniform / linear schedule"]
    D --> E["Hyperparameter Transfer & Regularization<br/>AR batch size and LR transfer / weight decay norm control"]
    E --> F["Optimal DLM Configuration Output<br/>Optimal parameters N_opt, token count D_opt, epochs e_opt"]
```

### Key Designs

**1. Compute-Constrained Scaling Law: Dual Derivation and Data-Hungry Dynamics**
To address how to allocate parameters $N$ and tokens $D$ under a fixed FLOPs budget $C$, Quokka triangulates evidence using IsoFLOPs profiling and parametric loss fitting. Across 9 fixed compute budgets ranging from $3\times 10^{18}$ to $1\times 10^{21}$ FLOPs, parabolic fits over IsoFLOP slices identify optimal loss minima. In parallel, a five-parameter empirical loss function decomposes total error into irreducible entropy $E$, model capacity error $A/N^\alpha$, and training dataset error $B/D^\beta$:

$$L(N, D) \approx 2.413 + \frac{798.6}{N^{0.379}} + \frac{4604.9}{D^{0.378}}$$

Both approaches consistently yield scaling exponents $a \approx 0.50$ and $b \approx 0.50$ ($N_{\text{opt}} \propto C^{0.5}$, $D_{\text{opt}} \propto C^{0.5}$), proving that parameters and tokens should scale in lockstep with compute, mirroring AR models. However, Quokka reveals a substantially shifted proportionality constant: the data multiplier $k_D$ spans $4.10 \sim 7.70$, which is 2.2 to 6.7 times larger than that of Chinchilla ($1.15 \sim 1.88$). Because DLMs perturb input sequences with noise and must learn to reconstruct missing information, they are substantially more data-hungry in single-epoch training, dictating that compute-optimal DLMs should favor smaller models trained on larger text corpora.

**2. Data-Constrained Scaling & Overfitting U-Curves: Effective Data Size and Peak Epoch Dynamics**
Under real-world data bottlenecks where unique tokens $U_D$ are bounded but compute is flexible, repeated training triggers overfitting due to the bias-variance tradeoff. Because prior AR data-constrained laws enforce non-increasing validation curves, Quokka models the true U-shaped loss landscape across 23,145 training trajectories. It introduces an effective data quantity $D'$ defined as the product of a monotonic learning term and an exponential penalty term:

$$D' = U_D \cdot e^{p_e} \cdot \exp\left(-\left(\frac{\max(0, e-1)}{e_p}\right)^\gamma\right), \quad e_p = c_p \frac{U_D^{m_p}}{N^{k_p}}$$

The peak overfitting epoch $e_p$ scales as $e_{\text{opt}} \propto U_D^{0.39} / N^{0.55}$, indicating that expanding the unique data pool delays overfitting while increasing parameter capacity accelerates it. For single-epoch runs ($e \le 1$), the exponential penalty naturally evaluates to 1, gracefully recovering the compute-constrained power law. This closed-form solution predicts the maximum viable epochs before validation degradation occurs (e.g., a 10B model on 1T unique tokens tolerates approximately 1,098 epochs before degradation).

**3. Absorbing Mask State Transition Kernel: Outperforming Uniform Discrete Diffusion**
In discrete state transition matrix design, the authors compare uniform diffusion against absorbing masked diffusion at the 1B parameter scale on 96B tokens. Uniform diffusion corrupts tokens by uniformly replacing them with random vocabulary items, requiring the reverse process to map arbitrary embeddings back to clean tokens. In contrast, absorbing diffusion transitions clean tokens exclusively to a special $[MASK]$ token, reframing denoising as fill-in-the-blank contextual prediction. Empirical evaluations demonstrate that absorbing masked diffusion dramatically outperforms uniform diffusion on both pretraining loss and downstream reasoning benchmarks. Diagnostic probes indicate that while uniform models readily distinguish noisy tokens from clean ones, their bottleneck lies in transforming arbitrary noisy embeddings into ground-truth representations.

**4. Diffusion Schedules, Curricula, and Objectives: Linear Schedules and Variational ELBO**
Investigating the forward noise schedule $\alpha_t$, the authors evaluate linear ($\alpha_t = 1-t$), quadratic ($\text{poly2}, \alpha_t = 1-t^2$), and cosine trajectories. Linear scheduling yields the strongest and most stable performance across pretraining loss and MMLU benchmarks due to its well-balanced noise gradients, whereas cosine scheduling heavily degrades performance. Furthermore, adopting an easy-to-hard noise sampling curriculum via a sliding Gaussian window (biasing $t$ toward cleaner samples early on before shifting to higher noise) accelerates early convergence and slightly improves final evaluation scores. Regarding training objectives, while the unweighted MaskGIT loss exhibits rapid early convergence, the principled variational ELBO loss with importance weight $w(t;\alpha) = \frac{\alpha'_t}{\alpha_t - 1}$ ultimately achieves superior end-of-training loss and downstream accuracy.

### Loss & Training
The continuous-time learning objective for masked diffusion models optimizes the variational evidence lower bound (ELBO) on log-likelihood, formulated as:

$$\mathcal{L} = \int_{0}^{1} w(t;\alpha)\; \mathbb{E}_{q_{t|0}(x_t \mid x_0)}\left[\sum_{i: x_t^{(i)}=m} -\log p_\theta\left(x_0^{(i)} \mid x_t\right)\right] \mathrm{d}t$$

For the standard linear schedule $\alpha_t = 1-t$, the importance weighting term simplifies neatly to $w(t) = 1/t$.

Optimization hyperparameters transfer directly from autoregressive scaling literature:
- **Batch Size**: 1B models exhibit comparable convergence with batch sizes of 256 and 1024, while 4096 lags noticeably behind, indicating that diffusion objectives do not alter the critical batch size regime.
- **Learning Rate**: Peak learning rates of $1\times 10^{-4}$ to $2\times 10^{-4}$ combined with cosine annealing provide optimal generalization.
- **Weight Decay**: In single-epoch training, omitting weight decay slightly accelerates initial convergence. However, during extensive multi-epoch repetition, weight decay is essential for constraining parameter L2 norms, preventing logits from exploding and avoiding numerical precision collapse under bf16 formats.

## Key Experimental Results

### Main Results
The scaling law coefficients for Quokka in comparison with Chinchilla, along with compute-optimal parameter and token allocations, are presented below:

| Setup / Metric | Approach | Irreducible Loss $E$ | Parameter Exponent $a$ | Data Exponent $b$ | Multiplier $k_N$ | Multiplier $k_D$ |
|---|---|---|---|---|---|---|
| Chinchilla (AR) | IsoFLOPs / Bivariate | - | 0.50 | 0.50 | 0.09 | 1.88 |
| Chinchilla (AR) | Parametric Loss Fit | 1.69 | 0.46 | 0.54 | 0.60 | 0.28 |
| **Quokka (DLM)** | **IsoFLOPs Profiles** | **-** | **0.51** | **0.49** | **0.02** | **7.70** |
| **Quokka (DLM)** | **Parametric Loss Fit** | **2.41** | **0.50** | **0.50** | **0.04** | **4.10** |

Head-to-head resource allocation on the compute-optimal frontier:

| Model Parameters $N$ | Quokka Optimal Compute (FLOPs) | Quokka Optimal Tokens $D$ | Chinchilla Compute (FLOPs) | Chinchilla Tokens $D$ |
|---|---|---|---|---|
| 400M | $9.46 \times 10^{19}$ | 39.3 B | $1.92 \times 10^{19}$ | 8.0 B |
| 1B | $5.62 \times 10^{20}$ | 93.5 B | $1.21 \times 10^{20}$ | 20.2 B |
| 10B | $4.96 \times 10^{22}$ | 825.2 B | $1.23 \times 10^{22}$ | 205.1 B |
| 67B | $2.01 \times 10^{24}$ | 5.0 T | $5.76 \times 10^{23}$ | 1.5 T |
| 175B | $1.30 \times 10^{25}$ | 12.4 T | $3.85 \times 10^{24}$ | 3.7 T |

### Ablation Study
Maximum viable epochs before overfitting degradation ($e_{\text{opt}}$) under data constraints across model sizes and unique data sizes:

| Parameters $N$ \ Unique Tokens $U_D$ | 100M Tokens | 1B Tokens | 10B Tokens | 100B Tokens | 1T Tokens |
|---|---|---|---|---|---|
| 400M | 175 epochs | 430 epochs | 1057 epochs | 2593 epochs | 6357 epochs |
| 1B | 105 epochs | 260 epochs | 641 epochs | 1572 epochs | 3857 epochs |
| 10B | 29 epochs | 73 epochs | 181 epochs | 447 epochs | 1098 epochs |
| 67B | 9 epochs | 25 epochs | 63 epochs | 157 epochs | 388 epochs |
| 175B | 4 epochs | 14 epochs | 37 epochs | 93 epochs | 229 epochs |

Joint optimal parameter and epoch allocation under fixed unique data budgets and unconstrained compute:

| Unique Tokens $U_D$ | Optimal Parameters $N_{\text{opt}}$ | Optimal Epochs $e_{\text{opt}}$ | Required Compute (FLOPs) |
|---|---|---|---|
| 100M Tokens | 95 M | 356 epochs | $2.04 \times 10^{19}$ |
| 1B Tokens | 222 M | 569 epochs | $7.59 \times 10^{20}$ |
| 10B Tokens | 518 M | 910 epochs | $2.83 \times 10^{22}$ |
| 100B Tokens | 1.6 B | 1151 epochs | $1.11 \times 10^{24}$ |
| 1T Tokens | 3.7 B | 1842 epochs | $4.12 \times 10^{25}$ |

### Key Findings
- **High Data-Hungriness**: DLMs consistently require 2–5x more training tokens than AR counterparts under identical FLOPs constraints. For example, for LLaDA's training compute budget ($1.1\times 10^{23}$ FLOPs), its configuration of an 8B model with 2.3T tokens deviates from compute optimality; Quokka estimates the optimal allocation as a 15B parameter model trained on 1.2T tokens.
- **Higher Irreducible Loss**: DLMs exhibit an irreducible loss of $E \approx 2.41$ compared to Chinchilla's 1.69. This discrepancy arises because discrete diffusion models optimize an ELBO variational bound with intrinsic corruption gaps, rather than exact negative log-likelihood.
- **Overfitting Sensitivity**: The onset of overfitting scales as $e_{\text{opt}} \propto U_D^{0.39}/N^{0.55}$, demonstrating that increasing unique high-quality data is the most reliable defense against overfitting, whereas scaling model size on fixed corpora precipitates rapid performance degradation.

## Highlights & Insights
- **First Systematic DLM Scaling Foundation**: Provides the community with the first quantitative roadmap for training billion-scale discrete diffusion models, superseding heuristic tuning and unfounded AR assumptions.
- **Information Denoising Cost**: Establishes that the increased data hunger of DLMs stems from the stochastic information destruction inherent in forward diffusion, requiring higher total token exposure to compensate for masked signals.
- **Novel Parametric Overfitting Model**: Resolves the limitation of monotonic loss formulations by factoring validation loss into a learning progression term and an exponential penalty, accurately capturing empirical U-shaped overfitting curves.

## Limitations & Future Work
- **Tokenizer and Evaluation Domain Dependency**: The absolute coefficients depend on the GPT-2 tokenizer and C4 validation distributions, which may shift when using modern byte-level tokenizers or specialized programming/mathematical datasets.
- **Double Descent Approximation**: A small fraction of extremely long multi-epoch runs exhibited double descent; the current formulation truncates the second peak in favor of a single-descent U-curve.
- **Omission of Post-Training and Test-Time Scaling**: Focuses strictly on pretraining; scaling laws for reinforcement learning, chain-of-thought verification, and test-time diffusion decoding remain open areas for future investigation.

## Related Work & Insights
- **vs Chinchilla (Hoffmann et al., 2022)**: While Chinchilla established that parameters and data should scale proportionally 1:1 for autoregressive models, Quokka demonstrates that while DLMs share the 1:1 scaling pace, their data intercept multiplier is significantly larger, requiring 2–5x more tokens.
- **vs Data-Constrained AR Scaling (Muennighoff et al., 2023)**: Muennighoff et al. enforced a monotonically non-increasing validation curve that failed to reflect overfitting; Quokka introduces a multiplicative exponential penalty that successfully models U-shaped generalization surfaces.
- **vs LLaDA (Nie et al., 2025)**: LLaDA demonstrated the empirical feasibility of training dense DLMs from scratch; Quokka contextualizes LLaDA's 8B/2.3T configuration on the scaling frontier, providing a rigorous reference frame for future architectures.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The first comprehensive scaling law and overfitting formulation specifically derived for discrete diffusion language models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 7M to 11B parameters across more than 23,000 training runs, providing an extraordinarily rigorous empirical foundation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant mathematical formulation, and well-organized experimental transitions.
- Value: ⭐⭐⭐⭐⭐ Serves as an indispensable handbook for architectural choices, budget planning, and pretraining schedules for next-generation diffusion language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Characterizing Memorization in Diffusion Language Models: Generalized Extraction and Sampling Effects](https://en.papernotes.org/NeurIPS2026/llm_nlp/characterizing_memorization_in_diffusion_language_models_generalized_extraction/)
- [\[NeurIPS 2026\] Reconsidering Positional Supervision in Masked Diffusion Language Model Training](https://en.papernotes.org/NeurIPS2026/llm_nlp/reconsidering_positional_supervision_in_masked_diffusion_language_model_training/)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models](gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l.md)

</div>

<!-- RELATED:END -->
