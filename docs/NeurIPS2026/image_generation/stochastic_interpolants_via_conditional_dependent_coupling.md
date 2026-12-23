---
title: >-
  [Paper Note] Stochastic Interpolants via Conditional Dependent Coupling
description: >-
  [NeurIPS 2026][Image Generation][Stochastic Interpolants] This paper introduces CDC-FM, a unified multi-stage flow matching framework operating in pixel space via Conditional Dependent Coupling (CDC), parameterizing a coarse-to-fine trajectory with a single shared Diffusion Transformer to achieve end-to-end optimization, significantly lower transport costs, and an FID of 1.81 on ImageNet-256.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Stochastic Interpolants"
  - "Conditional Dependent Coupling"
  - "Multi-stage Flow Matching"
  - "Diffusion Transformer"
  - "Pixel-space Generation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/stochastic_interpolants_via_conditional_dependent_coupling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/stochastic_interpolants_via_conditional_dependent_coupling/) for clean math rendering, diagrams, and cross-venue search.

# Stochastic Interpolants via Conditional Dependent Coupling

**Conference**: NeurIPS 2026  
**arXiv**: [2509.23122](https://arxiv.org/abs/2509.23122)  
**Area**: Image Generation  
**Keywords**: Stochastic Interpolants, Conditional Dependent Coupling, Multi-stage Flow Matching, Diffusion Transformer, Pixel-space Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/stochastic_interpolants_via_conditional_dependent_coupling/](https://en.papernotes.org/NeurIPS2026/image_generation/stochastic_interpolants_via_conditional_dependent_coupling/)  

## TL;DR
This paper introduces CDC-FM, a unified multi-stage flow matching framework operating in pixel space via Conditional Dependent Coupling (CDC), parameterizing a coarse-to-fine trajectory with a single shared Diffusion Transformer to achieve end-to-end optimization, significantly lower transport costs, and an FID of 1.81 on ImageNet-256.

## Background & Motivation
High-dimensional continuous image generation continues to face a fundamental tension between computational efficiency and sample fidelity. Dominant latent diffusion approaches rely on pretrained Variational Autoencoders (VAEs) to compress images into lower-dimensional representations. While this drastically cuts down the compute demands of the generative backbone, the irreversible compression incurs substantial loss of high-frequency textures and details, and the disjoint two-stage design prevents joint end-to-end training between the tokenizer and the generative model. Conversely, generating images directly in raw pixel space preserves uncompressed fine-grained information, but suffers from extreme computational inefficiency and prohibitive inference costs due to the curse of dimensionality.

To address these limitations, cascaded and multi-stage architectures have been proposed to decompose image synthesis into hierarchical coarse-to-fine scales. However, most existing frameworks employ separate, resolution-specific models for each stage, which prohibits parameter sharing, hampers cross-scale knowledge transfer, and prevents end-to-end optimization. More critically, prior multi-stage approaches typically maintain high levels of unstructured noise across intermediate targets. Because early stages target semantically vague, near-Gaussian data, the conditional distributions across different classes or prompts exhibit minimal KL divergence, inevitably leading to inaccurate distribution modeling and compounded error accumulation across stages.

The key angle of attack in this work is that by conditioning the source distribution directly on the target distribution at each stage and strictly setting the target to the true downsampled image distribution, one can drastically shorten the transport path while guaranteeing faithful distribution learning. **The core idea is to introduce a Conditional Dependent Coupling (CDC) strategy that structures the multi-stage stochastic interpolant as a sequential Markov chain, modeling the entire process with a single unified DiT backbone to achieve end-to-end pixel-space generation with provably minimal transport cost.**

## Method

### Overall Architecture
CDC-FM decomposes the generation of high-resolution images into $K$ progressive coarse-to-fine stages (e.g., $K=4$ cascading across resolutions). Stage $k=1$ is responsible for generating a base low-resolution image from standard Gaussian noise. Subsequent stages $k > 1$ refine the resolution via Conditional Dependent Coupling: the output of the preceding stage is upsampled and perturbed with a small stage-dependent noise to serve as the initial state, which is transported toward the target downsampled ground-truth image. Crucially, the entire multi-stage trajectory is parameterized by a single unified Diffusion Transformer (DiT), enabled by resolution embeddings and rescaled timesteps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian Noise<br/>x_0^(1) ~ N(0, σ² I)"] --> B["Stage 1: Low-res Generation<br/>Noise-to-image Flow Matching"]
    B --> C["Output x̂_1^(1)<br/>Base Low-res Representation (d_1)"]
    C --> D["Conditional Dependent Coupling<br/>U_2 Upsampling + Perturbation σ_2 ζ_2"]
    D --> E["Stage 2: Mid-res Refinement<br/>Image-to-image Flow Matching"]
    E --> F["Iterative CDC Refinement<br/>U_k Upsampling + Decayed Noise σ_k ζ_k"]
    F --> G["Stage K: Full-res Detail Refinement<br/>High-frequency Synthesis at Minimal Cost"]
    G --> H["Final High-Fidelity Image x̂_1^(K)"]
```

### Key Designs

**1. Conditional Dependent Coupling and Markovian Chain Decomposition: Eliminating High Transport Costs**

Standard diffusion models and independent interpolants sample unstructured noise independently at every scale, forcing probability trajectories to traverse massive distances across high-dimensional spaces. CDC reconfigures the joint data distribution across all stages. Conditioned on the true high-resolution image $x^{(K)}$, the data couplings at distinct stages are conditionally independent: $\rho^{(k)}(x_0^{(k)}, x_1^{(k)} \mid x^{(K)}) \perp\!\!\!\perp \rho^{(k^*)}(x_0^{(k^*)}, x_1^{(k^*)} \mid x^{(K)})$. At any refinement stage $k > 1$, the source sample $x_0^{(k)}$ is deterministically coupled to the target ground truth $x_1^{(k)}$:
$$x_0^{(k)} = m_k(x_1^{(k)}) + \sigma_k \zeta_k = U_k(D_k(x_1^{(k)})) + \sigma_k \zeta_k$$
where $D_k$ denotes neighborhood-averaging downsampling, $U_k$ is nearest-neighbor replication upsampling, and $\zeta_k \sim \mathcal{N}(0, I_{d_k})$. This induces a Markovian sequence at inference time: $\rho(\hat{x}_0^{(1)}, \dots, \hat{x}_1^{(K)}) = \rho^{(1)}(\hat{x}_0^{(1)}, \hat{x}_1^{(1)}) \prod_{k=2}^K \rho^{(k)}(\hat{x}_0^{(k)}, \hat{x}_1^{(k)} \mid \hat{x}_1^{(k-1)})$. By orthogonally decomposing image signal energy across multiresolution levels (Theorem 2), the total transport cost of the direct single-stage baseline is $L_A = \sum_{k=1}^K \mathbb{E}[|\tilde{\epsilon}^{(k)}|^2] + d_K \sigma^2$, whereas the CDC multi-stage cost is $L_B = \sum_{k=1}^K \mathbb{E}[|\tilde{\epsilon}^{(k)}|^2] + d_1 \sigma^2 + \sum_{k=2}^K d_k \sigma_k^2$. Because high-dimensional noise displacement is eliminated, it strictly holds that $L_A > L_B$.

**2. Stochastic Diminishing Strategy: Scale-wise Decoupling of Diversity and High-frequency Details**

In generative modeling, global semantic diversity, overall layout, and coarse attributes are established primarily in the initial stages of synthesis, while high-resolution refinement stages primarily require deterministic completion of high-frequency textures and micro-edges. Capitalizing on this insight, CDC introduces a geometric diminish factor $\gamma \ge 1$ to scale the stage-dependent noise:
$$\sigma_k = \gamma^{-(k-1)} \sigma, \quad 2 \le k \le K$$
With $\gamma = 2.0$, as spatial resolution doubles ($d_k = 2^{k-1} d_1$), the injected variance decreases geometrically. Consequently, the noise contribution to the total computational load across all stages sums to a constant $K d_1^2 \sigma^2$, which is exponentially smaller than the direct model's $2^{2(K-1)} d_1^2 \sigma^2$ load (Theorem 3). This diminishing noise straightens the ODE trajectories, stabilizing integration and reducing the number of function evaluations (NFE).

**3. Unified DiT Parameterization with Resolution Embeddings: Fostering Cross-scale Knowledge Sharing**

Rather than maintaining separate neural backbones for each resolution level, CDC-FM parameterizes all $K$ flow matching vector fields using a single shared Diffusion Transformer $b^\theta$. To inform the network of the current operating scale, the absolute spatial resolution $r_k$ after patch projection is mapped via sinusoidal positional encodings into a resolution embedding $e_k = E(r_k)$, which is merged with the timestep embedding via cross-attention. Simultaneously, global normalized time $t \in [0, 1]$ across stages $[t_0^k, t_1^k]$ is rescaled to local stage time $\tau = \frac{t - t_0^k}{t_1^k - t_0^k} \in [0, 1]$, providing a consistent dynamic scale across resolutions for joint gradient optimization.

**4. Uniform Classifier-Free Guidance Across Stages: Eliminating Complex Guidance Scheduling**

In previous multi-stage or cascaded frameworks, because intermediate representations are semantically diffuse and fail to represent accurate condition-specific distributions, practitioners had to manually handcraft heuristic, stage-dependent CFG schedules. Under the CDC formulation, every stage $k$ accurately models the true condition-specific marginal $\rho_1^{(k)}(x_1^{(k)} \mid x^{(K)}, \mathbf{c})$. As a result, standard Classifier-Free Guidance (CFG) can be applied with a single constant guidance scale $S_{\text{cfg}}$ across all stages:
$$b_{\text{cfg}}^\theta(z, \tau, e_k; \mathbf{c}, S_{\text{cfg}}) = (1 - S_{\text{cfg}}) b^\theta(z, \tau, e_k, \varnothing) + S_{\text{cfg}} b^\theta(z, \tau, e_k, \mathbf{c})$$
ensuring both algorithmic elegance and plug-and-play robustness without extra hyperparameter tuning.

### A Worked Example
Generating a $256 \times 256$ ImageNet sample conditioned on a class label across $K=4$ stages:
1. **Stage 1 ($64 \times 64$)**: Draw standard Gaussian noise $x_0^{(1)} \sim \mathcal{N}(0, \sigma^2 I_{d_1})$. Integrate the velocity field over rescaled time $\tau \in [0, 1]$ using $N_1 = 6$ Euler steps with CFG scale $S_{\text{cfg}} = 3.0$ to produce coarse semantic outline $\hat{x}_1^{(1)}$.
2. **Stage 2 ($128 \times 128$)**: Upsample $\hat{x}_1^{(1)}$ via nearest replication and perturb with $\sigma_2 \zeta_2$ ($\sigma_2 = 0.5 \sigma$) to form $\hat{x}_0^{(2)}$. Run $N_2 = 6$ steps to resolve object parts and mid-frequency structures into $\hat{x}_1^{(2)}$.
3. **Stage 3 & 4 ($256 \times 256$)**: Progressively upsample and inject decayed perturbation $\sigma_k = 0.25 \sigma$. Over straight sub-trajectories of $N_k = 6$ steps, synthesize micro-textures and sharp boundaries to output final image $\hat{x}_1^{(K)}$. The full generation takes only $3 \times 6 \times 2 = 36$ NFE (or $6 \times 4 \times 2 = 48$ NFE), significantly faster than the 500 NFE required by single-stage diffusion models.

### Loss & Training
During training, each batch randomly samples global time $t \sim \mathcal{U}[0, 1]$, maps it to active stage index $k = \operatorname*{arg\,k}\{t \in [t_0^k, t_1^k]\}$, and computes rescaled time $\tau = \frac{t - t_0^k}{t_1^k - t_0^k} \in [0, 1]$. Target image $x^{(K)} \sim p_{\text{data}}$ is downsampled to ground-truth state $x_1^{(k)} = D_{K \to k}(x^{(K)})$. Source state $x_0^{(k)}$ is drawn from $\mathcal{N}(0, \sigma^2 I_{d_1})$ when $k=1$, or via CDC $x_0^{(k)} = U_k(D_k(x_1^{(k)})) + \sigma_k \zeta_k$ when $k > 1$. The linear interpolant and constant target velocity are:
$$I_\tau^{(k)} = (1 - \tau) x_0^{(k)} + \tau x_1^{(k)}, \quad \dot{I}_\tau^{(k)} = x_1^{(k)} - x_0^{(k)}$$
With condition dropout probability $p_\varnothing$ applied to conditioning token $\mathbf{c}$, the model minimizes the mean squared velocity matching loss:
$$\mathcal{L}_{\text{cfg}}(\theta) = \mathbb{E}\left[ \| b^\theta(I_\tau^{(k)}, \tau, e_k, \bar{\mathbf{c}}) - \dot{I}_\tau^{(k)} \|_2^2 \right]$$
The model employs a 28-layer DiT architecture (1152 embedding dimension, 16 attention heads, 677M parameters) with patch size 4, optimized via AdamW ($\text{lr} = 1 \times 10^{-4}$, $\beta_1=0.9, \beta_2=0.95$) and bfloat16 mixed precision.

## Key Experimental Results

### Main Results
On the ImageNet-1k $256 \times 256$ class-conditional benchmark, CDC-FM achieves competitive performance against state-of-the-art GANs, diffusion models, autoregressive models, and multi-stage architectures:

| Model / Method | Params | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ | NFE | Latency (s) |
|---|---|---|---|---|---|---|---|
| BigGAN (GAN) | 112M | 6.95 | 224.5 | 0.89 | 0.38 | 1 | 1.46 |
| StyleGAN (GAN) | 166M | 2.30 | 265.1 | 0.78 | 0.53 | 1 | 0.96 |
| ADM (Diffusion) | 554M | 10.94 | 101.0 | 0.69 | 0.63 | 250×2 | 9.46 |
| LDM-4-G (Latent Diff) | 400M | 3.60 | 247.7 | - | - | 250×2 | 4.18 |
| DiT-XL/2 (Latent Diff) | 675M | 2.27 | 278.2 | 0.83 | 0.57 | 250×2 | 3.66 |
| SiT-XL/2 (Interpolant) | 675M | 2.06 | 270.3 | 0.82 | 0.59 | 250×2 | 3.53 |
| VDM++ (Diffusion) | 2.0B | 2.12 | 267.7 | - | - | - | - |
| SiD2 (Pixel Diff) | 2.0B | 1.72 | - | - | - | - | - |
| MaskGIT (Masked AR) | 227M | 6.18 | 182.1 | 0.80 | 0.51 | 8 | 0.97 |
| MAR-H (Masked AR) | 943M | 1.55 | 303.7 | 0.81 | 0.62 | 256×2 | 1.23 |
| VAR-d30 (Scale AR) | 2.0B | 1.92 | 323.1 | 0.82 | 0.59 | 10×2 | 1.12 |
| PixelFlow (Multi-stage Flow) | 677M | 1.98 | 282.1 | 0.81 | 0.60 | - | - |
| PaGoDA (Multi-stage Diff) | 0.9B | 1.56 | 259.6 | - | 0.59 | - | - |
| **CDC-FM (Ours, 16 steps)** | 677M | 1.97 | 298.2 | 0.80 | 0.58 | 2×4×2 | 1.31 |
| **CDC-FM (Ours, 32 steps)** | 677M | 1.87 | 301.8 | 0.82 | 0.60 | 4×4×2 | 2.66 |
| **CDC-FM (Ours, 48 steps)** | 677M | **1.81** | **304.3** | **0.83** | **0.61** | 6×4×2 | 5.18 |

On the higher-resolution ImageNet-1k $512 \times 512$ benchmark, CDC-FM maintains high fidelity:

| Model / Method | Params | FID ↓ | IS ↑ |
|---|---|---|---|
| BigGAN | - | 8.43 | 177.9 |
| ADM | 554M | 7.72 | 172.7 |
| DiT-XL/2 | 675M | 3.04 | 240.8 |
| VDM++ | 2.0B | 2.65 | 278.1 |
| U-ViT | 501M | 4.05 | 263.8 |
| SiD2 | 2.0B | 2.19 | - |
| MaskGIT | 227M | 7.32 | 156.0 |
| MAGVIT-v2 | 307M | 3.07 | 324.3 |
| MAR-L | 481M | 2.74 | 205.2 |
| VAR-d36-s | 2.0B | 2.63 | 303.2 |
| PaGoDA | 0.9B | 1.80 | 251.3 |
| **CDC-FM (Ours)** | 684M | **2.65** | **307.4** |

### Ablation Study
Ablation and hyperparameter sensitivity studies on ImageNet-1k $256 \times 256$:

| Parameter / Dimension | Search Range | Optimal Setting | Observed Metrics | Key Empirical Insight |
|---|---|---|---|---|
| Diminish Factor $\gamma$ | $\gamma \in [1.0, 5.0]$ (step 0.5) | $\gamma = 2.0$ | Lowest FID score | As $\gamma$ increases, high-res trajectories become straighter and inference time drops monotonically; beyond $\gamma > 2.5$, over-restricted noise dampens diversity and degrades FID. |
| CFG Scale $S_{\text{cfg}}$ | $S_{\text{cfg}} \in [1.0, 6.0]$ | $S_{\text{cfg}} = 3.0$ | Peak FID & IS trade-off | Elevating $S_{\text{cfg}}$ up to 3.0 substantially enhances fidelity and precision; exceeding 4.0 leads to saturation and mode truncation. |
| Steps per Stage $N_k$ | $N_k \in \{2, 4, 6\}$ | $N_k = 6$ | FID 1.81, IS 304.3 | Even with only 2 steps per stage (total 16 NFE), the model achieves 1.97 FID, demonstrating that sub-trajectories are exceptionally straight. |

### Key Findings
- **High-speed few-step synthesis in pixel space**: With as few as 16 function evaluations (NFE = 16, 1.31s per sample), CDC-FM reaches an FID of 1.97, outperforming 500-NFE DiT-XL/2 (2.27 FID) and PixelFlow (1.98 FID).
- **Single backbone eliminates cascading overhead**: Unifying all stages into a single 677M DiT allows cross-resolution representation sharing without the multiplied memory footprint of multi-network cascades.
- **Strict linear inference scaling**: Empirical latency across resolutions $64 \to 128 \to 256 \to 512$ exhibits a strict linear relationship with image size, validating Theorem 3 and breaking the quadratic complexity barrier typically encountered in pixel-space generation.

## Highlights & Insights
- **Geometric Noise Diminishing Rule**: Tying generative stochasticity directly to visual hierarchy through $\sigma_k = \gamma^{-(k-1)} \sigma$ mathematically curtails unnecessary transport in high-dimensional pixel spaces.
- **Ground-Truth Downsampled Targets Fix Multi-Stage Degeneracy**: Enforcing each stage to predict true downsampled image targets prevents intermediate representations from collapsing into ambiguous Gaussian noise, ensuring sharp condition-specific gradients.
- **Unified CFG Without Schedule Tuning**: Because distribution alignment is exact at each stage, a single uniform guidance scale $S_{\text{cfg}}$ controls generation without requiring handcrafted stage-wise decay schedules.

## Limitations & Future Work
- **Author-admitted limitations**: The current validation is focused on class-conditional ImageNet synthesis; scaling to multi-billion parameter foundation backbones trained on massive open-domain text-to-image datasets remains for future exploration.
- **Observed limitations**: Downsampling is implemented via simple average pooling. For images with intricate high-frequency geometry or fine line structures, anti-aliasing filters could further improve cross-stage structural coherence.
- **Future directions**: Integrating CDC with Consistency Flow or shortcut distillation could potentially enable 1-to-2 step real-time pixel-space high-resolution video and 3D texture synthesis.

## Related Work & Insights
- **vs PixelFlow**: PixelFlow also explores cascaded pixel flow matching but maintains noisy targets across intermediate stages, leading to weaker semantic conditioning; CDC-FM uses ground-truth downsampled targets and CDC coupling, improving ImageNet-256 FID from 1.98 to 1.81 under identical 677M parameter scale.
- **vs DiT / SiT**: DiT and SiT perform single-stage flow matching in VAE latent space; CDC-FM eliminates latent compression artifacts by generating directly in pixel space, while achieving faster sampling speed via decomposed sub-trajectories.
- **vs VAR / MAR**: Autoregressive visual models suffer from sequential token dependency and autoregressive error accumulation; CDC-FM utilizes continuous flow matching across Markovian stages, allowing ODE-based parallel generation with smoother probability trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant conditional dependent coupling formulation that bridges multi-stage stochastic interpolants with Markovian structure.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across ImageNet 256 and 512 resolutions with detailed latency, NFE, and parameter sweeps.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical justification, featuring clear energy decompositions and formal transport cost theorems.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling and practical paradigm for end-to-end, high-resolution pixel-space image generation without VAEs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Latent Stochastic Interpolants](../../ICLR2026/image_generation/latent_stochastic_interpolants.md)
- [\[ICLR 2026\] Generative Modeling from Black-Box Corruptions via Self-Consistent Stochastic Interpolants](../../ICLR2026/image_generation/generative_modeling_from_black-box_corruptions_via_self-consistent_stochastic_in.md)
- [\[NeurIPS 2025\] BoltzNCE: Learning Likelihoods for Boltzmann Generation with Stochastic Interpolants](../../NeurIPS2025/image_generation/boltznce_learning_likelihoods_for_boltzmann_generation_with_stochastic_interpola.md)
- [\[NeurIPS 2026\] Bridge Graphical Models: Coupling, Projection, and Current-Preserving Dynamics for Generative Modeling](https://en.papernotes.org/NeurIPS2026/image_generation/bridge_graphical_models_coupling_projection_and_current-preserving_dynamics_for_/)
- [\[NeurIPS 2026\] Coreset-Induced Conditional Velocity Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/coreset-induced_conditional_velocity_flow_matching/)

</div>

<!-- RELATED:END -->
