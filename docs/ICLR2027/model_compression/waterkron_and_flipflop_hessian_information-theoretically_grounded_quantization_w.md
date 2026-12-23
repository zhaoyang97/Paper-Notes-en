---
title: >-
  [Paper Note] WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians
description: >-
  [ICLR 2027][Model Compression][Post-Training Quantization] Extends waterfilling rate allocation to two-sided GPTQ via WaterKron, introduces a Kronecker-Hessian mismatch factor, and derives the FlipFlop Hessian that consistently improves 2-bit LLM quantization.
tags:
  - ICLR 2027
  - Model Compression
  - Post-Training Quantization
  - Kronecker-Factored Hessian
  - Rate-Distortion Theory
date: 2026-12-19
content_hash: 4d99db22a81e4e41
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/) for clean math rendering, diagrams, and cross-venue search.

# WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians

**Conference**: ICLR 2027  
**arXiv**: [2609.14706](https://arxiv.org/abs/2609.14706)  
**OpenReview**: [https://openreview.net/forum?id=khyAiOYkPl](https://openreview.net/forum?id=khyAiOYkPl)  
**Area**: Model Compression  
**Keywords**: Post-Training Quantization, Kronecker-Factored Hessian, Waterfilling Rate Allocation, FlipFlop Hessian, Rate-Distortion Theory  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/](https://en.papernotes.org/ICLR2027/model_compression/waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/)  

## TL;DR
This paper extends high-rate waterfilling precision allocation to two-sided GPTQ (WaterKron), characterizes its full-Hessian distortion through an explicit Kronecker-Hessian mismatch factor $\Phi$, and derives the FlipFlop Hessian via Gaussian covariance fitting, consistently outperforming input-only, marginal, and Frobenius-based Hessians in 2-bit LLM quantization.

## Background & Motivation
Weight-only post-training quantization (PTQ) algorithms such as GPTQ reduce memory footprints by propagating quantization errors across correlated input channels under a quadratic layer-output loss $\mathbb{E}\|Vx - Wx\|_2^2$. Because the Hessian of this objective takes the form $\mathbb{E}[xx^T] \otimes I_m$, standard GPTQ captures input geometry while treating all output channels as independent and isotropic. Two recent lines of work have pushed past this limitation from orthogonal angles: two-sided GPTQ extensions (such as BoA, YAQA, and FastKron) replace the identity output factor with a general Kronecker-factored Hessian $A \otimes B$, while information-theoretic approaches like WaterSIC combine unbounded integer grids with entropy coding and show that waterfilling column scales derived from reverse Cholesky diagonals approach the input-sided rate-distortion lower bound within roughly $0.255$ bits.

Combining these two threads exposes a fundamental open question: since $A \otimes B$ is only a tractable surrogate for the true $mn \times mn$ Hessian $H$ (typically the Fisher information matrix $\mathbb{E}[xx^T \otimes gg^T]$), what criterion should govern the choice of factors $A$ and $B$? Existing methods either assume statistical independence between inputs and gradients (Marginal approximation) or run power iteration to minimize the Frobenius distance $\|H - A \otimes B\|_F$ (Frobenius approximation, as in YAQA). Neither criterion is grounded in quantization distortion, and empirically, extra Frobenius iterations often degrade performance, even falling behind input-only WaterSIC on 8B models.

This paper approaches the factor-selection problem directly through high-rate information theory by computing the asymptotic distortion of two-sided waterfilling under the true full Hessian $H$. **Core idea: unify two-sided GPTQ with row- and column-dependent waterfilling scales in WaterKron, isolate the multiplicative cost of Kronecker approximation via the mismatch factor $\Phi(H, A \otimes B)$, and minimize $\Phi$ through classical matrix-normal flip-flop updates to obtain the FlipFlop Hessian.**

## Method

### Overall Architecture
Given a linear layer weight matrix $W \in \mathbb{R}^{m \times n}$ together with calibration inputs $x \in \mathbb{R}^n$ and output gradients $g \in \mathbb{R}^m$, the pipeline first approximates the full Fisher matrix $H = \mathbb{E}[xx^T \otimes gg^T]$ with Kronecker factors $A \in \mathbb{R}^{n \times n}$ and $B \in \mathbb{R}^{m \times m}$ using alternating FlipFlop updates driven by the mismatch factor $\Phi$. Next, reverse Cholesky decompositions of $A$ and $B$ yield row and column waterfilling scales $(\alpha, \beta)$ under WaterKron. Finally, two-sided GPTQ performs sequential adaptive rounding to produce an unbounded integer matrix $Z$ for entropy coding, which reconstructs the quantized weights as $V = \beta \alpha^T \odot Z$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Weights W + Calibration Pairs (x, g)"] --> B["FlipFlop Hessian Approximation<br/>Alternating Updates for Factors A, B"]
    B --> C["Kronecker-Hessian Mismatch Factor Φ<br/>Minimizes Full-Hessian Distortion"]
    C --> D["WaterKron Two-Sided Rate Allocation<br/>Reverse-Cholesky Scales α, β"]
    D --> E["Two-Sided GPTQ + Entropy Coding<br/>Output V = β αᵀ ⊙ Z"]
```

### Key Designs

**1. FlipFlop Hessian Approximation: Replacing additive Frobenius fitting with matrix-normal MLE**

Working directly with the full Fisher matrix $H = \mathbb{E}[xx^T \otimes gg^T]$ is computationally infeasible for large linear layers, while minimizing $\|H - A \otimes B\|_F$ via power iteration misaligns with rate-distortion error and deteriorates as iterations proceed. Using the mismatch objective $\Phi(H, A \otimes B)$ derived for full-Hessian distortion, the authors express $\mathrm{tr}(H(A \otimes B)^{-1})$ as $\mathbb{E}\,\mathrm{tr}(B^{-1} G A^{-1} G^T)$ where $G = gx^T$. Although no closed-form global solution exists, fixing one factor reduces minimizing $\Phi$ over the other to an AM-GM equality condition, yielding the alternating fixed-point updates:

$$A_{k+1} \propto \mathbb{E}\big[(g^T B_k^{-1} g)\, xx^T\big], \qquad B_{k+1} \propto \mathbb{E}\big[(x^T A_{k+1}^{-1} x)\, gg^T\big]$$

These updates recover the classical flip-flop algorithm for maximum likelihood estimation of matrix-normal covariances, which is guaranteed to converge to a unique fixed point (up to global scaling) whenever $H$ is positive definite. Strikingly, replacing the inverse weights $B_k^{-1}$ and $A_{k+1}^{-1}$ with $B_k$ and $A_{k+1}$ recovers exactly the Frobenius power iteration. Whereas Frobenius fitting acts as an additive approximation dominated by large eigenvalues, the FlipFlop Hessian acts as a multiplicative approximation that balances curvature across all eigendirections via inverse-covariance weighting.

**2. Kronecker-Hessian Mismatch Factor $\Phi$: Quantifying the asymptotic penalty of surrogate curvature**

Achieving near-optimal distortion under the surrogate metric $D_{A,B}$ does not guarantee low error under the true full-Hessian distortion $D_H = \frac{1}{mn}\mathbb{E}_W[\|(\mathrm{vec}(V) - \mathrm{vec}(W))^T H^{1/2}\|_F^2]$. Under iid Gaussian weights and the high-rate limit where transformed quantization errors become uniformly distributed inside a hypercube fundamental region, the authors show that running WaterKron with $A \otimes B$ incurs full-Hessian distortion $D_H \asymp \frac{2\pi e}{12} \sigma_W^2 |H|^{1/(mn)} \Phi(H, A \otimes B) 2^{-2R}$, where the mismatch factor is defined as:

$$\Phi(H, A \otimes B) := \frac{\mathrm{tr}(H(A \otimes B)^{-1}) / (mn)}{|H|^{1/(mn)} \cdot |A|^{-1/n} |B|^{-1/m}}$$

This multiplicative penalty admits two illuminating interpretations. Geometrically, $\Phi$ equals the ratio of the arithmetic mean to the geometric mean of the generalized eigenvalues of $(H, A \otimes B)$, so $\Phi \ge 1$ with equality if and only if $H \propto A \otimes B$. Statistically, $\log \Phi$ is directly proportional to the minimum KL divergence $\min_{s>0} D_{\mathrm{KL}}(\mathcal{N}(0, H)\,\|\,\mathcal{N}(0, s \cdot A \otimes B))$ between zero-mean Gaussians, which turns optimal Kronecker Hessian selection directly into a Gaussian covariance-fitting problem.

**3. WaterKron Two-Sided Rate Allocation: Joint row-column scaling with a 0.255-bit gap**

WaterSIC allocates variable precision only across columns via input-sided scales $\alpha$, leaving row scales uniform at $\beta = (1, \dots, 1)$ and ignoring output curvature heterogeneity. By viewing two-sided GPTQ on $(W, A, B)$ as standard one-sided GPTQ on $\mathrm{vec}(W)^T$ with Kronecker covariance $A \otimes B$ and using the identity $\mathrm{RevCholesky}(A \otimes B) = L^{(A)} \otimes L^{(B)}$, the paper proves that optimal precision allocation sets $\alpha_j = \sqrt{\gamma}|A|^{1/(2n)} / L_{j,j}^{(A)}$ and $\beta_i = \sqrt{\gamma}|B|^{1/(2m)} / L_{i,i}^{(B)}$.

From the lattice perspective of Babai's nearest-plane algorithm, fixing the bit rate fixes the volume of the rectangular error cell, and these row-column scales reshape that cell into a hypercube to minimize mean squared distortion. In the high-rate regime with ideal entropy coding, WaterKron achieves $D_{A,B} = \frac{2\pi e}{12} \sigma_W^2 |A|^{1/n} |B|^{1/m} 2^{-2R}(1+o(1))$, preserving the same $\frac{1}{2}\log(2\pi e / 12) \approx 0.255$-bit asymptotic gap to the two-sided information-theoretic lower bound. Because every weight entry $(i, j)$ now carries a distinct composite scale $\alpha_j \beta_i$, per-column Huffman coding no longer suffices and arithmetic coding variants are needed; the framework also subsumes and generalizes SoftWater's diagonal output-curvature allocation.

## Key Experimental Results

### Main Results
Experiments quantize all transformer-block linear layers (excluding embeddings and language-modeling heads) of six Llama-3 (1B/3B/8B) and Qwen3 (1.7B/4B/8B) models at a target rate of 2 bits per weight. Calibration uses 256 sequences of 2048 tokens from Pile10k with unquantized activations $x$, empirical Fisher gradients $g$, and $0.1\times$ mean-diagonal damping on every Hessian factor; orthogonal enhancements such as rotations, drift correction, or lattice codebooks are deliberately omitted to isolate the Hessian choice. The table below summarizes WikiText-2 KL divergence (against the unquantized model) and perplexity (PPL):

| Model | Unquantized PPL | Input (WaterSIC) KL / PPL | Marginal KL / PPL | Frobenius-1 KL / PPL | FlipFlop-2 KL / PPL | FlipFlop-3 KL / PPL |
|-------|-----------------|---------------------------|-------------------|----------------------|---------------------|---------------------|
| Llama-3.2-1B | 9.8 | 1.60 / 49.3 | 0.98 / 26.3 | 0.91 / 24.4 | **0.76** / **21.0** | **0.76** / 21.1 |
| Llama-3.2-3B | 7.8 | 0.72 / 15.8 | 0.71 / 15.6 | 0.68 / 15.2 | **0.57** / **13.7** | 0.58 / 13.8 |
| Llama-3.1-8B | 6.2 | 0.62 / 11.6 | 0.64 / 11.9 | 0.67 / 12.2 | 0.55 / 10.9 | **0.54** / **10.8** |
| Qwen3-1.7B | 16.7 | 1.11 / 37.2 | 1.09 / 36.1 | 0.90 / 28.8 | **0.68** / 24.0 | 0.69 / **23.8** |
| Qwen3-4B | 13.7 | 0.61 / 19.7 | 0.58 / 19.2 | 0.61 / 18.9 | 0.53 / 18.6 | **0.52** / **18.3** |
| Qwen3-8B | 9.7 | 0.45 / 13.0 | 0.47 / 13.1 | 0.49 / 13.6 | **0.42** / **12.7** | **0.42** / **12.7** |

### Ablation Study
To evaluate how alternating iterations affect Frobenius versus FlipFlop updates (initialized at $A_0 = I_n$, updating $B$ then $A$ per iteration), the table below reports 1 to 3 iterations on Llama-3.2-1B and Llama-3.1-8B across both Pile10k and WikiText-2:

| Config | Llama-3.2-1B (Pile10k KL / PPL) | Llama-3.2-1B (WT2 KL / PPL) | Llama-3.1-8B (Pile10k KL / PPL) | Llama-3.1-8B (WT2 KL / PPL) | Note |
|--------|---------------------------------|-----------------------------|---------------------------------|-----------------------------|------|
| Input (WaterSIC) | 1.14 / 22.5 | 1.60 / 49.3 | 0.41 / 7.9 | 0.62 / 11.6 | Input-sided Hessian only |
| Marginal | 0.70 / 14.6 | 0.98 / 26.3 | 0.40 / 7.9 | 0.64 / 11.9 | Assumes $x$ and $g$ independent |
| Frobenius-1 | 0.62 / 13.5 | 0.91 / 24.4 | 0.42 / 8.0 | 0.67 / 12.2 | Helps on 1B, already worse than Input on 8B |
| Frobenius-2 | 0.74 / 15.2 | 1.09 / 29.4 | 0.47 / 8.4 | 0.69 / 12.5 | Degrades substantially with a second iteration |
| Frobenius-3 | 0.75 / 15.2 | 1.06 / 28.6 | 0.47 / 8.4 | 0.68 / 12.3 | Remains inferior to both FlipFlop and Frobenius-1 |
| FlipFlop-1 | 0.57 / 12.7 | 0.83 / 22.6 | 0.35 / 7.5 | 0.60 / 11.4 | Outperforms all baselines in a single iteration |
| FlipFlop-2 | **0.53** / **12.3** | **0.76** / **21.0** | **0.34** / **7.3** | 0.55 / 10.9 | Clear second-iteration improvement |
| FlipFlop-3 | **0.53** / **12.3** | **0.76** / 21.1 | **0.34** / **7.3** | **0.54** / **10.8** | Essentially converged by iterations 2–3 |

### Key Findings
- **Frobenius fitting degrades with iteration depth**: Across all six models, moving from Frobenius-1 to Frobenius-2 or Frobenius-3 consistently worsens KL divergence and perplexity. On 8B models (Llama-3.1-8B and Qwen3-8B), even Frobenius-1 (WikiText-2 PPL 12.2 and 13.6) underperforms input-only WaterSIC (11.6 and 13.0), empirically validating that $\|H - A \otimes B\|_F$ is the wrong objective for quantization.
- **Fast convergence and consistent gains from FlipFlop**: A single FlipFlop iteration already surpasses Input, Marginal, and Frobenius baselines across every model; the second iteration yields another noticeable drop (for example, reducing Llama-3.2-1B WikiText-2 PPL from 49.3 to 21.0 and Qwen3-1.7B from 37.2 to 24.0), and iteration 3 essentially converges, keeping calibration cost modest.
- **Consistent across bit rates**: Rate-sweep curves on Llama-3.2-1B show that FlipFlop dominates the KL and perplexity Pareto frontier over a wide range of target bit rates, not just at 2 bits per weight.

## Highlights & Insights
- **Multiplicative mismatch over additive Frobenius error**: Showing that full-Hessian quantization distortion scales with the AM/GM ratio $\Phi(H, A \otimes B)$ of generalized eigenvalues reframes Hessian approximation from Euclidean matrix fitting to Gaussian KL divergence minimization. That shift cleanly explains why Frobenius-optimal Kronecker factors can hurt quantization.
- **A single matrix inversion separates Frobenius from FlipFlop**: The two alternating updates are algebraically mirror images—Frobenius weights outer products by $g^T B g$ and $x^T A x$, whereas FlipFlop uses $g^T B^{-1} g$ and $x^T A^{-1} x$. Inverting the conditioning matrices prevents dominant eigendirections from drowning out smaller curvatures and resolves the 8B degradation observed in prior two-sided methods.
- **Transferable curvature-selection principle**: The mismatch factor $\Phi$ applies beyond WaterKron whenever a Kronecker surrogate approximates a high-dimensional curvature matrix. Pruning, second-order optimization (such as K-FAC variants), and structured compression can adopt the same KL / AM-GM criterion to evaluate and construct factored preconditioners.

## Limitations & Future Work
- **GPU decoding overhead of entropy coding**: As noted by the authors, WaterKron inherits the practical deployment bottleneck of Huffman-GPTQ and WaterSIC. Because joint row-column scaling assigns a unique composite scale $\alpha_j \beta_i$ to every weight entry, column-wise Huffman coding loses efficiency and arithmetic coding is harder to implement as fast GPU kernels; hardware-native compression or dense-plus-sparse outlier splitting remains necessary.
- **High-rate theory versus low-rate practice**: All rate-distortion theorems rely on the high-rate limit $\gamma \to 0$ and iid Gaussian weight assumptions, whereas practical LLM quantization and all main tables operate at 2 bits per weight. Although empirical trends match the theory closely, characterizing error non-uniformity in the low-rate regime remains open.
- **Isolated evaluation without orthogonal PTQ enhancers**: To keep comparisons clean, the experiments omit random or learned rotations (QuaRot, SpinQuant), activation drift correction (Qronos), and lattice codebooks, and they do not report downstream task accuracy or inference throughput. Integrating FlipFlop Hessians into full state-of-the-art PTQ pipelines is an immediate next step.

## Related Work & Insights
- **vs WaterSIC (Lifar et al., 2026; Ordentlich & Polyanskiy, 2026)**: WaterSIC derives near-optimal column waterfilling scales under the input-sided Hessian $\mathbb{E}[xx^T]$, achieving a 0.255-bit asymptotic gap. This paper lifts that theory to two-sided Kronecker geometry and solves the surrogate Hessian selection problem, consistently beating WaterSIC across all tested LLMs.
- **vs YAQA / FastKron / GPTQ-2D (Tseng et al., 2026; Birnick & Saab, 2026; Chen et al., 2026a)**: Prior two-sided GPTQ works established the algorithmic framework and fast implementations using Marginal or Frobenius power-iteration Hessians. WaterKron proves that Frobenius approximation is suboptimal under rate-distortion theory and replaces it with equally lightweight FlipFlop updates that deliver substantially lower KL and perplexity.
- **vs SoftWater (Cavalcanti & Wilson, 2026)**: SoftWater introduces row- and column-dependent grid scales for softmax layers using a diagonal approximation of the output curvature $B$. WaterKron handles arbitrary positive-definite output factors $B$ and subsumes SoftWater as a special case within a unified two-sided rate-distortion framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Bridges rate-distortion theory, generalized eigenvalue mismatch, and matrix-normal flip-flop MLE to resolve a core bottleneck in two-sided quantization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Cleanly isolates Hessian choices across six 1B–8B Llama-3 and Qwen3 models with iteration and rate sweeps, though downstream task accuracy and kernel speed are not evaluated.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition where lattice geometry intuition, theoretical theorems, and empirical diagnostics align tightly.
- Value: ⭐⭐⭐⭐⭐ Establishes an information-theoretic criterion for Kronecker-factored Hessians and offers a drop-in FlipFlop update that consistently improves low-bit LLM quantization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[CVPR 2025\] FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation](../../CVPR2025/model_compression/fima-q_post-training_quantization_for_vision_transformers_by_fisher_information_.md)
- [\[ICLR 2027\] JARQ: Joint Alternating Refinement for Quantization](jarq_joint_alternating_refinement_for_quantization.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ICLR 2026\] HEAPr: Hessian-based Efficient Atomic Expert Pruning in Output Space](../../ICLR2026/model_compression/heapr_hessian-based_efficient_atomic_expert_pruning_in_output_space.md)

</div>

<!-- RELATED:END -->
