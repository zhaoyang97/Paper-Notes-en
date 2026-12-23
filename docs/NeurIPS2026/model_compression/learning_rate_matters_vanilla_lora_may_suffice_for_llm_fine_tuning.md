---
title: >-
  [Paper Note] Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-Tuning
description: >-
  [NeurIPS 2026][Model Compression][Low-Rank Adaptation] Through a systematic audit of 64 published LoRA studies and extensive hyperparameter sweeps across diverse LLM scales, this paper demonstrates that vanilla LoRA matches advanced variants within a 1%–2% margin once learning rates are properly tuned, with optimal ranges explained by Hessian loss curvature.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "Low-Rank Adaptation"
  - "Learning Rate Sensitivity"
  - "Hyperparameter Tuning"
  - "Loss Curvature"
  - "Empirical Benchmark Re-evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/learning_rate_matters_vanilla_lora_may_suffice_for_llm_fine_tuning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/learning_rate_matters_vanilla_lora_may_suffice_for_llm_fine_tuning/) for clean math rendering, diagrams, and cross-venue search.

# Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-Tuning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.04998](https://arxiv.org/abs/2602.04998)  
**Code**: [https://github.com/yuang-lee/lr-matters-lora](https://github.com/yuang-lee/lr-matters-lora)  
**Area**: Model Compression  
**Keywords**: Low-Rank Adaptation, Learning Rate Sensitivity, Hyperparameter Tuning, Loss Curvature, Empirical Benchmark Re-evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/learning_rate_matters_vanilla_lora_may_suffice_for_llm_fine_tuning/](https://en.papernotes.org/NeurIPS2026/model_compression/learning_rate_matters_vanilla_lora_may_suffice_for_llm_fine_tuning/)  

## TL;DR
Through a systematic audit of 64 published LoRA studies and extensive hyperparameter sweeps across diverse LLM scales, this paper demonstrates that vanilla LoRA matches advanced variants within a 1%–2% margin once learning rates are properly tuned, with optimal ranges explained by Hessian loss curvature.

## Background & Motivation
Parameter-efficient fine-tuning (PEFT) has become the de facto paradigm for specializing modern large language models (LLMs) to vertical domains. Among the diverse array of PEFT formulations, Low-Rank Adaptation (LoRA) remains the standard workhorse by injecting trainable low-rank decomposition matrices alongside frozen pretrained weights, allowing zero-latency model serving post-merging. Despite its widespread adoption, vanilla LoRA frequently lags behind full-parameter fine-tuning on mathematically and algorithmically demanding tasks. This apparent performance deficit has catalyzed a plethora of advanced LoRA variants, ranging from initialization designs (e.g., PiSSA, MiLoRA, LoRA-GA) and architectural reformulations (e.g., DoRA, RandLoRA, GraLoRA) to optimizer dynamics alignment (e.g., LoFT), reporting double-digit accuracy leaps over standard LoRA.

However, a comprehensive audit of 64 prior publications from leading AI conferences and journals uncovers a pervasive methodological loophole: fewer than 30% of these works tuned the learning rate for baselines, and only a single study jointly tuned learning rate, batch size, and rank. Because neural network optimization is notoriously sensitive to hyperparameter configurations and different parameterized structures operate within distinct optimization spaces, evaluating baselines with fixed or narrowly inherited hyperparameters creates an illusion of algorithmic progress. A newly proposed variant that appears to drastically outperform vanilla LoRA may simply be operating in its preferred learning rate sweet spot, while vanilla LoRA is starved in a suboptimal regime.

This systemic evaluation gap risks sending the community down an unproductive path of excessive architectural complexity. **The core idea of this work is to systematically re-evaluate nine representative advanced LoRA variants alongside vanilla LoRA across mathematical reasoning, commonsense QA, code generation, and instruction following, demonstrating that once learning rates are properly tuned, vanilla LoRA achieves near-parity (within 1%–2%) with the top variants, with their optimal learning rate discrepancies theoretically explained by the top eigenvalue of the loss Hessian.**

## Method
Rather than proposing an overly complicated parameterization, this work constructs a rigorous, controlled benchmarking protocol and a theoretical second-order curvature framework to assess LoRA fine-tuning dynamics across models ranging from 0.6B to 13B.

### Overall Architecture
The evaluation framework comprises four coordinated components: an empirical audit of prior literature, multi-dimensional grid optimization, cross-rank behavioral categorization, and loss Hessian eigenvalue estimation. The protocol standardizes base models, prompt masking, and loss calculations, followed by broad grid exploration over learning rates, batch sizes, and ranks, and culminates in second-order spectral validation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Literature Audit<br/>Evaluate hyperparameter tuning in 64 prior studies"] --> B["Multivariate Grid Search<br/>Sweep LR across 1e-6 to 1e-3, BS, and Rank"]
    B --> C["Performance Parity & Rank Dynamics<br/>Demonstrate comparable peak metrics across variants"]
    C --> D["Loss Hessian Eigenvalue Analysis<br/>Lanczos algorithm computes curvature and explains LR"]
    D --> E["Practical Tuning Heuristics<br/>Formulate 5 actionable guidelines under compute constraints"]
```

### Key Designs
**1. Unified Benchmarking across Paradigmatic LoRA Families: Eliminating Implementation Bias**
To establish reliable conclusions, the benchmark integrates ten representative methods categorized into three distinct paradigms:
- **Initialization Variants**: Encompassing data-free QR decomposition (OLoRA), principal singular value decomposition (PiSSA), minor singular value decomposition (MiLoRA), dual-Gaussian random initialization (Init[AB]), and one-step full-gradient SVD initialization (LoRA-GA). Since these methods feature $B_0 A_0 \neq 0$, pretrained weights are cast into residual form $W_{\mathrm{res}} = W_{\mathrm{pre}} - B_0 A_0$ to align the initial state with the base model;
- **Architectural Modifications**: Comprising weight-decomposed direction/magnitude adaptation (DoRA), grid sub-block partitioning (GraLoRA), and full-rank random bases with trainable diagonal scaling (RandLoRA);
- **Optimization Adjustments**: Represented by low-rank projected momentum and gradient matching (LoFT).
All evaluations enforce a standardized scaling factor $\gamma_r = \alpha / r = 1$ (by setting $\alpha = r$), fixing learning rate schedulers and adapter placement across query, key, value, and projection modules to isolate core optimization behavior.

**2. Broad Multi-dimensional Grid Sweep: Decoupling Learning Rate and Batch Size Primacy**
Unlike prior work that confines searches to narrow vicinities (e.g., around $2\times 10^{-4}$), this benchmark executes a geometric grid of 16 learning rates spanning three orders of magnitude ($10^{-6}$ to $10^{-3}$) jointly across batch sizes $B \in \{16, 32, 64, 128, 256, 512\}$ and adapter ranks $r \in \{4, 8, 16, 32, 64, 128, 256\}$.
The empirical sweeps conclusively establish that **learning rate tuning is the primary factor driving peak downstream performance, whereas batch size selection plays a secondary role**. For example, under a fixed suboptimal learning rate of $2\times 10^{-5}$ for PiSSA, tuning batch sizes across $\{16, 64, 128\}$ yields a plateau of only 16.1% accuracy; fixing batch size and conducting a proper learning rate sweep unlocks 20.6%. Moreover, the optimal learning rate strictly follows a linear scaling relationship with batch size ($\eta^* \propto B$), mirroring canonical stochastic optimization principles.

**3. Characterization of Rank-Dependent Local Advantages: Dissecting Non-Universal Gains**
While peak performance across all methods converges within 1%–2% under optimal tuning, distinct fine-grained behaviors surface across the rank spectrum:
- **Low-Rank Regimes**: DoRA demonstrates its clearest edge at very low ranks ($r=8$, leading vanilla LoRA by ~1.1%), but this gap vanishes as rank grows. MiLoRA similarly benefits lower ranks but falls behind at higher ranks;
- **High-Rank Regimes**: PiSSA suffers noticeable performance deficits at low ranks ($r \leq 32$, trailing LoRA by up to 1.67%), but gradually surpasses vanilla LoRA by 0.2%–0.3% as rank expands to 128 and 256 due to richer principal component retention;
- **Mid-Rank Regimes**: Init[AB] attains modest advantages at intermediate ranks ($r=128$) on coding and math tasks, yet exhibits no meaningful gain at extreme ends.
These findings illustrate that isolated performance advantages reported in earlier literature were largely artifacts of evaluating models under specific, non-generalizable rank regimes.

**4. Second-Order Hessian Spectral Analysis: Mathematical Grounding for Optimal Learning Rates**
To explain why optimal learning rate ranges diverge by up to two orders of magnitude across variants, the study examines the local loss geometry parameterized by trainable parameters $\boldsymbol{\theta}$. In classical optimization theory and deep learning catapult dynamics, the optimal step size scales inversely with the loss surface sharpness, quantified by the maximum eigenvalue of the Hessian:
$$\eta^* \propto \frac{1}{\lambda_{\max}(\mathbf{H}(\boldsymbol{\theta}))}$$
Using the Lanczos algorithm with Hessian-vector products on downstream task data, layer-wise maximum eigenvalues $\lambda_{\max}$ are computed across transformer projection matrices. The spectral measurements reveal:
- Initialization variants introduce markedly sharper loss landscapes than vanilla LoRA. OLoRA and LoRA-GA exhibit initial curvatures up to 100× higher, explaining why they require learning rates roughly 18× smaller;
- PiSSA displays an approximate 10× elevation in $\lambda_{\max}$, directly matching its observed requirement for a 10× lower learning rate;
- Init[AB] and MiLoRA demonstrate curvature scales roughly 2× that of vanilla LoRA, aligning with their slightly lower optimal learning rates (1.8× and 3.2× lower, respectively).
Consequently, differences in optimal learning rate ranges are not arbitrary tuning quirks but direct mathematical consequences of the loss landscape curvature induced by each variant's initialization.

### Loss & Training
The fine-tuning objective is autoregressive cross-entropy computed strictly over target completion tokens, with prompt tokens masked. For Hessian computation, Lanczos iterations are executed in Float32 with Gram-Schmidt re-orthogonalization, utilizing $N=500$ downstream samples to reliably estimate curvature bounds. The paper distills five actionable heuristics for practitioners:
1. **Prioritize LR Tuning**: Fix batch size to small/medium values and sweep learning rate first;
2. **Mind Batch Scaling**: Scale initial learning rate proportionally when adjusting batch size;
3. **Calibrate via Curvature**: Run single-layer Hessian profiling (requiring ~10 minutes on an RTX A6000) to anchor the learning rate search window;
4. **Increase Rank for Stable Gains**: Elevating rank provides a reliable avenue for improved performance, provided learning rate is scaled downward accordingly;
5. **Prolong Training as Final Step**: Extending training duration yields monotonic improvements while shifting optimal learning rates only slightly downward (within a 3× factor).

## Key Experimental Results

### Main Results
The table below highlights performance on Gemma-3-1B on mathematical reasoning (subsampled MetaMathQA, evaluated on GSM8K + MATH) with rank $r=128$, demonstrating how tuning learning rates closes the performance gap across batch sizes:

| Method | Best BS | Best LR | Peak Acc (%) | Default LR Acc (LR=2e-4, BS=64) | Gap vs LoRA |
|---|---|---|---|---|---|
| **Vanilla LoRA** | 64 | 6.32e-4 | **20.46 ± 0.79** | 17.54 ± 0.29 | — (baseline) |
| **DoRA** | 64 | 6.32e-4 | **20.82 ± 0.32** | 17.66 ± 0.20 | +0.36 |
| **Init[AB]** | 64 | 6.32e-4 | **20.98 ± 0.33** | 17.89 ± 0.30 | +0.52 |
| **MiLoRA** | 16 | 2.00e-4 | **20.63 ± 0.67** | 19.56 ± 0.33 | +0.17 |
| **PiSSA** | 64 | 2.00e-4 | **20.68 ± 0.77** | 20.68 ± 0.77 | +0.22 |

On Qwen3-0.6B ($r=128, B=64$) evaluated across all ten methods, peak accuracies are similarly indistinguishable: GraLoRA reaches 49.63%, LoRA reaches 49.60%, and the lowest performer OLoRA records 48.79%, spanning a narrow window of only 0.84%.

### Ablation Study
The table below summarizes cross-rank ablations on Llama-2-7B across code generation (CodeFeedback, evaluated on HumanEval + MBPP) and mathematical reasoning at batch size $B=128$:

| Config & Method | Rank | Code Best LR | Code Acc (%) | Math Best LR | Math Acc (%) |
|---|---|---|---|---|---|
| **LoRA** | 8 | 6.32e-4 | 35.35 | 6.32e-4 | 32.92 |
| **DoRA** | 8 | 6.32e-4 | 33.35 | 6.32e-4 | 33.14 |
| **PiSSA** | 8 | 6.32e-4 | 33.55 | 6.32e-4 | 31.90 |
| **LoRA** | 32 | 6.32e-4 | 35.65 | 6.32e-4 | 35.66 |
| **DoRA** | 32 | 3.56e-4 | 35.45 | 3.56e-4 | 35.57 |
| **PiSSA** | 32 | 2.00e-4 | 35.00 | 2.00e-4 | 34.99 |
| **LoRA** | 128 | 6.32e-4 | 36.68 | 6.32e-4 | 35.91 |
| **DoRA** | 128 | 3.56e-4 | 38.12 | 3.56e-4 | 36.41 |
| **Init[AB]** | 128 | 6.32e-4 | **38.43** | 6.32e-4 | **36.72** |
| **PiSSA** | 128 | 2.00e-4 | 36.77 | 2.00e-4 | 35.83 |

In batch size scaling ablations extending up to $B=512$, performance for both LoRA and PiSSA steadily degrades once $B \geq 256$, demonstrating that excessive batch sizes compromise generalization despite comprehensive learning rate re-tuning.

### Key Findings
- **Performance Parity across Methods**: Once each method is evaluated at its empirical optimal learning rate, none of the advanced variants demonstrate substantial, consistent advantages over vanilla LoRA, invalidating claims of massive methodological breakthroughs driven by untuned baselines.
- **Curvature-Driven Learning Rate Shift**: Initializing adapters with singular components (PiSSA, OLoRA) creates sharper loss geometries, requiring 3× to 18× smaller step sizes than vanilla LoRA to prevent divergence.
- **Extreme Learning Rate Resilience**: While vanilla LoRA and DoRA collapse to zero accuracy when learning rates exceed $1.1\times 10^{-3}$, PiSSA preserves non-trivial accuracy (~27%), demonstrating unique robustness at extreme learning rates.

## Highlights & Insights
- **Crucial Empirical Reality Check**: Unmasks the pervasive "fixed hyperparameter evaluation trap" across PEFT literature, proving that vanilla LoRA remains a remarkably competitive baseline when properly calibrated.
- **Unifying Empirical Trends with Second-Order Geometry**: Connects disparate empirical learning rate requirements to loss Hessian spectral properties, transforming empirical heuristics into principled optimization theory.
- **Practical Resource-Saving Guidelines**: The observation that single-layer Hessian estimation can reliably predict optimal learning rate bands offers practitioners a computationally cheap shortcut to hyperparameter tuning.

## Limitations & Future Work
- **Model Scale Boundaries**: Experimental evaluations span 0.6B to 13B models; validation on 70B+ scales and non-autoregressive vision-language models remains open for exploration.
- **Fixed Secondary Hyperparameters**: Learning rate warm-up schedules, optimizer momentum coefficients, and weight decay parameters were kept constant to maintain tractable search budgets.
- **Focus on Benchmark Accuracy**: The study concentrates strictly on in-domain benchmark accuracy without probing tangential properties such as mitigation of catastrophic forgetting or cross-task interference.

## Related Work & Insights
- **vs Advanced LoRA Variants (DoRA, PiSSA, LoFT)**: These methods propose architectural splits, SVD initializations, or gradient projections to outperform LoRA; this paper proves their reported advantages largely dissolve under equal-effort optimization.
- **vs Empirical Re-evaluations in ML (Melis et al., Lucic et al.)**: Adheres to the rigorous empirical tradition that re-examined LSTMs, GANs, and optimizers, extending rigorous reproducibility standards to LLM adaptation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Delivers profound empirical and theoretical clarity rather than novel model architectures.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive audit of 64 papers, sweeps across 10 methods and 4 orders of magnitude of learning rates, supported by rigorous Hessian computations.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, transparently reasoned, and clearly presented.
- Value: ⭐⭐⭐⭐⭐ High-impact guidance for practitioners and researchers, curbing unnecessary tuning overhead and setting a higher standard for PEFT benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Re-examining Low Rank adaptation for private LLM fine-tuning](https://en.papernotes.org/NeurIPS2026/model_compression/re-examining_low_rank_adaptation_for_private_llm_fine-tuning/)
- [\[NeurIPS 2026\] Beyond LoRA vs. Full Fine-Tuning: Gradient-Guided Optimizer Routing for LLM Adaptation](https://en.papernotes.org/NeurIPS2026/model_compression/beyond_lora_vs_full_fine_tuning_gradient_guided_optimizer_routing_for_llm_adapta/)
- [\[NeurIPS 2026\] Hybrid-LoRA: Bridging Full Fine-Tuning and Low-Rank Adaptation for Post-Training](https://en.papernotes.org/NeurIPS2026/model_compression/hybrid_lora_bridging_full_fine_tuning_and_low_rank_adaptation_for_post_training/)
- [\[ICML 2026\] Geo-Expert: Fine-Tuning an 8B Model into an Expert-Level Geological Reasoning LLM via LoRA](../../ICML2026/model_compression/geo-expert_towards_expert-level_geological_reasoning_via_parameter-efficient_fin.md)
- [\[NeurIPS 2026\] Making LoRA Identifiable: Orthogonal Alignment for Continual Learning](https://en.papernotes.org/NeurIPS2026/model_compression/making_lora_identifiable_orthogonal_alignment_for_continual_learning/)

</div>

<!-- RELATED:END -->
