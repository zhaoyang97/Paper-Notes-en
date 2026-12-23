---
title: >-
  [Paper Note] LOTION: Smoothing the Optimization Landscape for Quantized Training
description: >-
  [NeurIPS 2026][model_compression][Quantization] LOTION smooths discontinuous quantized loss surfaces via unbiased randomized-rounding expectation, preserving global minima and deriving a lightweight Gauss-Newton curvature regularizer that outperforms STE-based QAT on INT4/FP4 LLMs.
tags:
  - NeurIPS 2026
  - model_compression
  - Quantization-Aware Training
  - Randomized Rounding
  - Loss Smoothing
  - Curvature Regularization
date: 2026-10-26
content_hash: cfa9ab4664be7497
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/lotion_smoothing_the_optimization_landscape_for_quantized_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/lotion_smoothing_the_optimization_landscape_for_quantized_training/) for clean math rendering, diagrams, and cross-venue search.

# LOTION: Smoothing the Optimization Landscape for Quantized Training

**Conference**: NeurIPS 2026  
**arXiv**: [2510.08757](https://arxiv.org/abs/2510.08757)  
**Area**: Model Compression  
**Keywords**: Neural Network Quantization, Quantization-Aware Training, Randomized Rounding, Loss Smoothing, Curvature Regularization  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/lotion_smoothing_the_optimization_landscape_for_quantized_training/](https://en.papernotes.org/NeurIPS2026/model_compression/lotion_smoothing_the_optimization_landscape_for_quantized_training/)  

## TL;DR
Addressing vanishing gradients and straight-through estimator (STE) instability caused by piecewise-constant quantizers in low-bit training, LOTION directly smooths the quantized loss surface using the expectation under unbiased randomized-rounding noise, preserving original global minima and yielding an equivalent diagonal Gauss-Newton curvature regularizer that significantly outperforms conventional QAT on 150M/300M language models in INT4 and FP4 precision.

## Background & Motivation
The deployment of large language models on modern hardware accelerators is increasingly bounded by memory bandwidth rather than raw arithmetic throughput. Streaming billions of parameters across the memory hierarchy dominates decoding latency, establishing low-precision quantization (e.g., INT4, FP4, and INT8) as an imperative standard for scalable training and serving. However, introducing a quantizer directly into the optimization loop induces a severe mathematical discontinuity: forward passes project continuous weights onto a discrete codebook, rendering the gradient zero almost everywhere and undefined at quantization step boundaries. Post-training quantization (PTQ) sidesteps this non-differentiable optimization by calibrating pretrained full-precision weights on surrogate objectives, but its fidelity degrades steeply at aggressive 4-bit precisions. Quantization-aware training (QAT) addresses this by inserting straight-through estimators (STE) that treat the non-differentiable quantizer as an identity map during backpropagation.

Despite widespread empirical adoption, heuristic gradient approximations like the STE lack formal convergence guarantees. Under aggressive INT4 or FP4 constraints, STE approximations suffer from violent gradient variance, oscillations, and premature saturation at suboptimal plateaus. Prior attempts to mitigate these issues have introduced heuristic gradient scaling factors, learnable step sizes, or progressive noise annealing schedules; however, these techniques require meticulous hyperparameter tuning and fail to resolve the core pathology: the underlying optimization surface remains a piecewise-constant step function where classical first-order and non-smooth convergence guarantees break down entirely.

The angle of attack in this work is to step away from heuristic backward-pass gradient surgery, drawing inspiration from Nesterov smoothing and randomized smoothing to construct a continuous surrogate directly on the loss surface. **Core idea: replace the discontinuous quantized objective with its expectation under unbiased randomized-rounding noise, which strictly preserves all global minima of the original discrete problem, is almost everywhere differentiable, and admits a closed-form second-order Taylor expansion interpretable as a lightweight diagonal Gauss-Newton curvature-aware regularizer.**

## Method

### Overall Architecture
LOTION (Low-precision Optimization via sTochastic-noIse smOothiNg) converts non-differentiable, piecewise-constant quantized optimization into a continuous, almost-everywhere differentiable stochastic optimization problem. The core model parameters are maintained and updated in standard full precision (FP32) without invoking heuristic STE backward substitutions. For the discontinuous mapping in the forward pass, LOTION defines the expected loss under an unbiased randomized rounding distribution as the optimization target. By taking a second-order Taylor expansion and substituting the Hessian with its positive semi-definite Gauss-Newton counterpart, the smoothed loss is resolved into the original full-precision loss augmented with a closed-form diagonal curvature penalty. The penalty intensity is determined by the local Hessian spectrum and the coordinate-wise rounding variance, steering optimization away from sharp minima that cannot tolerate discrete quantization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Full-Precision Weights w (FP32)"] --> B["Fine-Grained Shared-Scale Construction<br/>Compute absmax block scales s_B & offsets Δ_i"]
    B --> C["Unbiased Randomized Rounding Operator<br/>Expectation smoothing preserves global minima"]
    C --> D["Gauss-Newton Second-Order Regularization<br/>Empirical Fisher diagonal curvature estimate g_ii"]
    D --> E["Combined Objective Update: L(w) + 0.5 * λ * Σ g_ii * σ_i^2"]
    E --> F["Standard Optimizer Backward Pass (Adam/SGD)"]
    F -->|Exact gradients without STE replacement| A
    E --> G["Evaluation & Deployment: Deterministic RTN or Randomized RR Casting"]
```

### Key Designs

**1. Fine-Grained Shared-Scale Integer Quantization: Overflow-Free Block Scaling**

To avoid the computational and memory overhead associated with asymmetric zero-point offsets and explicit clipping, LOTION adopts a symmetric fine-grained shared-scale quantization framework (as seen in LLM.int8() and DeepSeek FP8). Weight tensors are partitioned into compact blocks $B$. For each block, an absolute maximum scale factor $s_B$ normalizes parameter values to the signed integer dynamic range $[-(2^{n-1}-1), 2^{n-1}-1]$:

$$s_B = \frac{\max_{i \in B} |w_i|}{2^{n-1}-1}, \quad z_i' = \frac{w_i}{s_B}, \quad z_i = \lfloor z_i' \rceil, \quad [\text{cast}(w)]_i = s_B z_i$$

Because $|w_i| \le (2^{n-1}-1)s_B$ holds by definition, the rounded integers satisfy $z_i \in [-(2^{n-1}-1), 2^{n-1}-1]$, guaranteeing that no explicit saturation clipping is needed. Crucially, scale factors $s_B$ dynamically track parameter updates during optimization, coupling the quantization lattice directly with the parameter trajectory.

**2. Unbiased Randomized-Rounding Smoother: Global-Minima-Preserving Continuous Surrogate**

To eliminate vanishing gradients across piecewise-constant steps, LOTION replaces the raw quantized loss $\mathcal{L}(\text{cast}(w))$ with its expectation under randomized-rounding noise: $\mathcal{L}_{\text{smooth}}(w) = \mathbb{E}_{q \sim \text{RR}(w)} [\mathcal{L}(q)]$. For scaled coordinates $z_i' = w_i / s_B$ with fractional distance $\Delta_i = z_i' - \lfloor z_i' \rfloor \in [0, 1]$ to the lower quantization threshold, randomized rounding rounds stochastically to adjacent bins:

$$R_i = \begin{cases} \lfloor z_i' \rfloor, & \text{w.p. } \lceil z_i' \rceil - z_i' = 1 - \Delta_i \\ \lceil z_i' \rceil, & \text{w.p. } z_i' - \lfloor z_i' \rfloor = \Delta_i \end{cases}, \quad \varepsilon_i = s_B (R_i - z_i')$$

This operator satisfies three foundational axioms: (1) **Unbiasedness**: $\mathbb{E}[\varepsilon_i] = 0$, meaning $\mathbb{E}_{q \sim \text{RR}(w)}[q] = w$; (2) **Continuity and Local Boundedness**: continuous under the Wasserstein-$2$ metric with respect to $L_2$ distance in parameter space; (3) **Grid Point Invariance**: for any $w \in Q$ where $\text{cast}(w) = w$, $\text{RR}(w)$ places probability 1 on $w$. The authors prove that $\mathbb{E}_{q \sim \text{RR}(w)}[\mathcal{L}(q)]$ is continuous and differentiable almost everywhere, ensuring standard non-smooth convergence guarantees. Most importantly, Lemma 2 proves $\min_{w \in \mathbb{R}^d} \mathbb{E}_{q \sim \text{RR}(w)} [\mathcal{L}(q)] = \min_{w \in \mathbb{R}^d} \mathcal{L}(\text{cast}(w))$, establishing that smoothing does not distort or displace any global minima of the original quantized landscape.

**3. Gauss-Newton Second-Order Regularization: Curvature-Aware Ridge Regularizer**

Directly sampling multiple randomized forward passes per iteration is computationally prohibitive. LOTION solves this by evaluating a second-order Taylor expansion of the smoothed loss. Because the expectation of the perturbation is strictly zero ($\mathbb{E}[\varepsilon] = 0$), the first-order gradient term drops out completely:

$$\mathcal{L}_{\text{smooth}}(w) = \mathcal{L}(w) + \frac{1}{2} \operatorname{tr}(H(w) \Sigma_\varepsilon(w)) + \mathcal{O}(\mathbb{E}[\|\varepsilon\|^3])$$

Because coordinates round independently, the covariance matrix is strictly diagonal: $\Sigma_\varepsilon = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$, where coordinate variance has an exact closed form $\sigma_i^2 = s_{B(i)}^2 \Delta_i (1 - \Delta_i)$. To prevent negative curvature instabilities in deep networks, the full Hessian is replaced by the positive semi-definite Gauss-Newton matrix $G(w) = \nabla_w f^\top \nabla_f^2 \ell \nabla_w f$, yielding the practical objective:

$$\mathcal{L}_{\text{GN}}(w) = \mathcal{L}(w) + \frac{1}{2} \sum_{i=1}^d g_{ii}(w) s_{B(i)}^2 \Delta_i (1 - \Delta_i)$$

This formula acts as an explicit, curvature-aware data-dependent $\ell_2$ ridge regularizer. The penalty is the product of directional curvature $g_{ii}(w)$ and rounding variance $s_B^2 \Delta_i (1 - \Delta_i)$. Parameters lying along sharp directions ($g_{ii}$ large) or halfway between grid points ($\Delta_i = 0.5$, maximizing variance at $0.25 s_B^2$) receive maximal regularization pressure, driving weights toward wide, flat valleys that naturally tolerate low-precision truncation.

### Loss & Training
In practical LLM pre-training setups where computing exact Gauss-Newton diagonals is expensive, LOTION employs the empirical Fisher information matrix diagonal as an efficient proxy, accumulating moving squared gradients identically to Adam: $g_{ii}(w) \approx \widehat{\mathbb{E}}[(\nabla_{w_i} \ell)^2]$.

To preserve computational efficiency and throughput, gradients are detached across the empirical Fisher diagonal (stop-gradient), and a global scaling factor $\lambda$ is introduced:

$$\mathcal{L}_{\text{LOTION}}(w) = \mathcal{L}(w) + \frac{\lambda}{2} \sum_{i=1}^d \operatorname{sg}[g_{ii}(w)] \cdot s_{B(i)}^2 \Delta_i (1 - \Delta_i)$$

Computing block scales $s_B$ and coordinate offsets $\Delta_i$ involves only lightweight element-wise tensor arithmetic, adding negligible overhead. Training proceeds in pure FP32 with standard optimizers (AdamW or SGD) without simulated forward fake-quantization. For downstream inference and checkpoint evaluation, weights are simply mapped using round-to-nearest (RTN) or randomized rounding (RR).

## Key Experimental Results

### Main Results
LOTION was evaluated across two benchmark settings: synthetic linear regression and two-layer linear networks ($d=12000$) exhibiting power-law Hessian spectra, and pre-training 150M and 300M parameter OLMo language models on the C4 corpus. Pre-training models followed Chinchilla-optimal token budgets (20× model parameters) and extended 5× Chinchilla budgets (100× tokens). Baselines include PTQ, QAT (using the straight-through estimator), and RAT (Rounding-Aware Training, simulating randomized rounding in the forward pass with STE backward passes).

The table below reports the final validation cross-entropy on C4 for the 150M language model under INT4 and INT8 precision:

| Method | Evaluation Metric | INT4 Val Loss | INT8 Val Loss |
|---|---|---|---|
| PTQ | RR | 4.686 | 3.092 |
| PTQ | RTN | 3.864 | 3.085 |
| RAT (STE Gradient) | RR | 3.608 | 3.090 |
| QAT (STE Gradient) | RTN | 3.315 | 3.079 |
| **LOTION (Ours)** | RR | **3.295** | **3.078** |
| **LOTION (Ours)** | RTN | **3.276** | **3.076** |

The table below summarizes final validation cross-entropy results for the 300M language model:

| Method | Evaluation Metric | INT4 Val Loss | INT8 Val Loss |
|---|---|---|---|
| PTQ | RR | 3.9745 | 3.0045 |
| PTQ | RTN | 3.6062 | 2.9992 |
| QAT (STE Gradient) | RTN | 3.2230 | 2.9972 |
| **LOTION (Ours)** | RR | **3.1772** | **2.9959** |
| **LOTION (Ours)** | RTN | **3.1031** | **2.9905** |

### Ablation Study
On the synthetic quadratic loss testbed ($d=12000$, power-law spectrum $\lambda_i \propto 1/i^{1.1}$), the ground-truth optimal parameter $w^*$ is known analytically. The table below presents the INT4 quantized validation loss across methods:

| Optimization Method | Evaluation Metric | INT4 Val Loss | Convergence & Theoretical Behavior |
|---|---|---|---|
| **LOTION (Ours)** | **RR** | **0.13988** | Monotonic smooth descent; finds points superior to raw $w^*$ under quantization |
| **LOTION (Ours)** | **RTN** | **0.14419** | Outperforms all baselines under standard round-to-nearest evaluation |
| PTQ | RTN | 0.20566 | Directly rounds ground-truth $w^*$, suboptimal on discrete grids |
| RAT | RR | 0.33230 | Lemma 3 proves gradient expectation equals vanilla gradient; lacks regularization |
| PTQ | RR | 0.40449 | Stochastically rounds $w^*$ without curvature-weighted variance suppression |
| QAT | RTN | 0.79181 | Suffers severe gradient oscillations; stalls at high-variance local plateau |

### Key Findings
- **Escaping STE Optimization Plateaus**: In extended 5× Chinchilla budget experiments on the 150M model, QAT early-plateaus due to persistent gradient noise from STE approximations. In contrast, LOTION's smoothed objective maintains a steady descent trajectory, expanding the validation loss gap over time.
- **Superiority in Non-Uniform FP4 Formats**: Under FP4 quantization (which offers higher resolution near zero and reduces overall truncation error), PTQ stalls early, while LOTION continues to outperform QAT, demonstrating robust generalizability across arbitrary quantization codebooks.
- **Theoretical Degeneracy of RAT Disproved**: The paper theoretically proves that for quadratic losses, calculating gradients on randomly rounded inputs (RAT) yields an expectation identically equal to the raw unquantized gradient ($\mathbb{E}_\varepsilon [\nabla \mathcal{L}(w+\varepsilon)] = \nabla \mathcal{L}(w)$), offering zero curvature regularization. This matches empirical findings where RAT (0.33230) performs far worse than LOTION (0.13988).

## Highlights & Insights
- **Exact Preservation of Global Minima**: Lemma 2 establishes that the expectation of the loss under continuous randomized-rounding noise shares the exact global minima of the original piecewise-constant quantized loss, eliminating surrogate drift.
- **Analytic Bridge from Noise to Curvature**: LOTION demonstrates that randomized rounding noise naturally induces a Gauss-Newton curvature penalty, replacing expensive multi-sample smoothing with a vectorized, single-pass $\mathcal{O}(d)$ regularizer.
- **Clean Full-Precision Pipeline**: Because optimization is carried out purely on full-precision weights with analytic regularizers, LOTION completely removes simulated fake-quantization operators from the forward and backward compute graphs.

## Limitations & Future Work
- **Residual Non-Smoothness at Bin Boundaries**: While continuous, the randomized-rounding smoothed loss still exhibits non-differentiable points at exact quantization step boundaries. Exploring continuous kernel-smoothed distributions that preserve global minima remains an open research direction.
- **Extension to Activation Quantization**: LOTION currently targets weight quantization. Extending adaptive stochastic noise smoothing to dynamic activation tensors across variable sequence lengths is a natural next step for full low-bit acceleration.

## Related Work & Insights
- **vs QAT with Straight-Through Estimators (Bengio et al., 2013)**: QAT relies on heuristic identity substitutions in backpropagation that lack formal convergence guarantees. LOTION optimizes an expected smoothed loss with true gradients, restoring convergence guarantees from non-smooth optimization.
- **vs NIPQ (Shin et al., 2023)**: NIPQ injects uniform noise proxies and learns auxiliary bit-width parameters that require complex tuning. LOTION derives closed-form curvature regularizers without introducing extra learnable parameters.
- **vs HAWQ (Dong et al., 2019)**: HAWQ uses Hessian spectra post hoc to allocate layer-wise bit-widths. LOTION directly integrates Gauss-Newton curvature into pre-training dynamics to guide weights into broad, quantization-resilient basins.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical proof uniting randomized rounding with Gauss-Newton curvature regularization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic landscape dynamics and 150M/300M LLMs across INT4, INT8, and FP4.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical progression from quadratic warm-up to general deep network formulations.
- Value: ⭐⭐⭐⭐☆ Offers a clean, principled, and high-throughput foundation for ultra-low-bit model training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Turning Stale Gradients into Stable Gradients: Coherent Coordinate Descent with Implicit Landscape Smoothing for Lightweight Zeroth-Order Optimization](../../ICML2026/model_compression/turning_stale_gradients_into_stable_gradients_coherent_coordinate_descent_with_i.md)
- [\[NeurIPS 2026\] StableVQ: Practical Guidelines for Stable Vector-Quantized Tokenizer Training](https://en.papernotes.org/NeurIPS2026/model_compression/stablevq_practical_guidelines_for_stable_vector-quantized_tokenizer_training/)
- [\[NeurIPS 2026\] Training Transformers for KV Cache Compressibility](training_transformers_for_kv-cache_compressibility.md)
- [\[ICLR 2026\] Fine-tuning Quantized Neural Networks with Zeroth-order Optimization](../../ICLR2026/model_compression/fine-tuning_quantized_neural_networks_with_zeroth-order_optimization.md)
- [\[NeurIPS 2026\] BLADE: Scalable Bi-Level Adaptive Data Selection for LLM Training](https://en.papernotes.org/NeurIPS2026/model_compression/blade_scalable_bi_level_adaptive_data_selection_for_llm_training/)

</div>

<!-- RELATED:END -->
