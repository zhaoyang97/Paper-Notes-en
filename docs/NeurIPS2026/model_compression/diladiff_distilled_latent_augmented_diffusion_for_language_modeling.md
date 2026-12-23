---
title: >-
  [Paper Note] DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling
description: >-
  [NeurIPS 2026][Model Compression][Diffusion Language Models] Addressing the severe quality degradation in masked discrete diffusion language models when decoding multiple tokens in parallel due to independent marginal assumptions, DiLaDiff couples a semantically regularized continuous latent space with MeanFlow ODE self-distillation, matching 200-step teacher performance in only 5 latent steps while achieving a 7× wall-time generation speedup.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "Diffusion Language Models"
  - "Continuous Latent Space"
  - "Masked Diffusion"
  - "MeanFlow Distillation"
  - "Fast Sampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/diladiff_distilled_latent_augmented_diffusion_for_language_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/diladiff_distilled_latent_augmented_diffusion_for_language_modeling/) for clean math rendering, diagrams, and cross-venue search.

# DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23605](https://arxiv.org/abs/2605.23605)  
**Code**: [https://jmlemercier.github.io/diladiff/](https://jmlemercier.github.io/diladiff/)  
**Area**: Model Compression  
**Keywords**: Diffusion Language Models, Continuous Latent Space, Masked Diffusion, MeanFlow Distillation, Fast Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/diladiff_distilled_latent_augmented_diffusion_for_language_modeling/](https://en.papernotes.org/NeurIPS2026/model_compression/diladiff_distilled_latent_augmented_diffusion_for_language_modeling/)  

## TL;DR
Addressing the severe quality degradation in masked discrete diffusion language models when decoding multiple tokens in parallel due to independent marginal assumptions, DiLaDiff couples a semantically regularized continuous latent space with MeanFlow ODE self-distillation, matching 200-step teacher performance in only 5 latent steps while achieving a 7× wall-time generation speedup.

## Background & Motivation
Diffusion generative models have emerged as a dominant paradigm for continuous data such as images, video, and audio, providing principled sampling via ordinary differential equation (ODE) solvers and robust distillation frameworks. Building on this success, masked diffusion language models (MDLMs) extend diffusion to categorical text by iteratively unmasking tokens. However, discrete diffusion models suffer from a harsh trade-off between sampling quality and throughput: to decode multiple tokens per forward pass, they must factorize the reverse posterior into independent token marginals, fundamentally disregarding the dense contextual dependencies intrinsic to natural language. In early sampling stages where masking ratios are near 100% and clean context is virtually absent, the gap between the true joint posterior and the factorized denoiser is severely amplified, causing parallel decoding of multiple tokens to quickly collapse into incoherent text.

Conversely, continuous text diffusion operating directly on continuous representations—such as one-hot vectors, word embeddings, or deep contextual states—recovers ODE solvers and distillation techniques, but consistently trails discrete counterparts in generation quality. This is largely governed by the fundamental tension between expressivity and decodability in text representations: shallow token embeddings can be retrieved easily via nearest-neighbor search but fail to encapsulate long-range sequence context, whereas deep contextual representations pack expressive global semantics but are notoriously difficult to decode back into discrete token sequences without distortion.

To resolve this dilemma—where discrete diffusion cannot safely decode tokens in parallel due to independent marginals and continuous diffusion struggles to reliably decode contextual latents—this work proposes a cascaded hybrid framework that anchors a continuous compressed latent prior to a discrete token-space decoder. **Core idea: train an auto-encoder with strong semantic regularization to capture global token correlations into a smooth continuous latent space, learn its prior via continuous diffusion with a tailored high-noise schedule, self-distill latent ODE trajectories into few steps using MeanFlow, and decode tokens in parallel using latent-conditioned discrete masked diffusion.**

## Method

### Overall Architecture
DiLaDiff consists of three tightly integrated components: First, a robust text auto-encoder is constructed by initializing its decoder from a pre-trained MDLM checkpoint and its encoder from pre-trained BERT contextual embeddings, subject to rigorous data-augmentation regularization. Second, a continuous latent diffusion model (LaDiff, parameterized by a Diffusion Transformer $\mathbf{z}_\psi$) learns the prior distribution over the encoder latent space, allowing the discrete decoder to break the token independence bottleneck under the conditioning of latent variable $\mathbf{z}$. Third, MeanFlow trajectory self-distillation compresses the continuous ODE trajectory into a student model $\mathbf{u}_\eta$, enabling high-quality latent generation in just 5 integration steps.

At inference time, generation begins by sampling a standard Gaussian noise vector $\mathbf{z}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. The distilled MeanFlow model rapidly solves the probability-flow ODE to yield the clean latent variable $\mathbf{z}$, which is denormalized and fed into the discrete masked decoder. Starting from a completely masked token sequence $\mathbf{x}_{t_N} \sim \pi_{\mathbf{m}}$, the decoder unmasks tokens in parallel over a small number of reverse discrete steps (e.g., $N_{\text{disc}} = 64$).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Latent Gaussian Noise z_T ~ N(0, I)"] --> B["MeanFlow Latent Trajectory Distillation<br/>Student Model u_η (N_cont=5 Fast Steps)"]
    B --> C["Continuous Semantic Latent z<br/>Coordinate-wise Denormalization (μ_z, σ_z)"]
    D["Fully Masked Sequence x_tN ~ [MASK]^L"] --> E["Regularized Auto-Encoder Decoder<br/>Zero-Conv Gated Cross-Attention Conditioning on z"]
    C --> E
    E --> F["Latent-Guided Discrete Masked Diffusion<br/>q(x_{s}|x_{t}, z) Factorized Parallel Reverse Decoding"]
    F --> G["Final Decoded Text Sequence x_0"]
```

### Key Designs

**1. Regularized Text Auto-Encoder: Balancing Latent Smoothness and Decoder Attention Drift**

To ensure that the continuous latent space can be modeled effectively by a generative diffusion process, the trade-off between reconstruction capacity and smoothness must be carefully controlled. Optimizing solely for reconstruction cross-entropy drives latent vectors apart into isolated, sparse clusters, resulting in an ill-conditioned latent space that diffusion models cannot learn. The authors construct a cross-attention encoder on top of deep BERT representations and apply coordinate-wise standardization using running training statistics. Crucially, strong augmentations are applied during auto-encoder training: BERT features undergo either coordinate masking with probability $p_{\text{mask}}^{\tilde{\mathbf{x}}} = 0.7$ or Gaussian noise injection with standard deviation $\sigma_{\text{reg}}^{\tilde{\mathbf{x}}} = 0.5$, while latent variables are also heavily masked and corrupted.

On the decoder side, initializing from scratch introduces instability; therefore, the decoder is initialized directly from a pre-trained MDLM checkpoint. To prevent the decoder from over-relying on the latent channel $\mathbf{z}$ and ignoring the clean unmasked context available in $\mathbf{x}_t$, new cross-attention layers are inserted between the MDLM self-attention layers and wrapped in zero-initialized pointwise convolutions (ZeroConv):
$$
\mathbf{h} \leftarrow \mathbf{h} + \text{ZeroConv}\left(\text{CrossAttention}\left(\text{ZeroConv}(\mathbf{h}); \mathbf{z}\right)\right)
$$
Furthermore, during training, the latent vector is completely replaced with Gaussian random noise with probability $p_{\text{dropout}}^{\mathbf{z}} = 0.75$, forcing the decoder to maintain its intrinsic unmasking capabilities while smoothly learning to incorporate latent guidance.

**2. Latent-Augmented Discrete Diffusion Factorization: Provably Mitigating Token Independence Errors**

Conventional MDLMs formulate reverse posterior transitions $q^\theta(\mathbf{x}_s \mid \mathbf{x}_t)$ under a naive independent marginal assumption, leading to acute failure when unmasking multiple tokens simultaneously. In DiLaDiff, conditioning the reverse posterior on the global latent variable $\mathbf{z}$ renders token-wise factorized sampling theoretically sound:
$$
q^\theta_{s|t}(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{z}) = \prod_{\ell} q^\theta_{s|t}\left(\mathbf{x}_s^\ell \mid \mathbf{x}_t^\ell, \mathbf{x}_0^\ell = \mathbf{x}_\theta^\ell(\mathbf{x}_t, \mathbf{z})\right)
$$
Marginalizing over the learned latent prior $p(\mathbf{z})$ guarantees that inter-token semantic correlations across the entire sequence are captured by $\mathbf{z}$, especially at large masking ratios $t \to 1$. Consequently, the discrete decoder can resolve dozens or hundreds of masked tokens simultaneously in a single forward pass without suffering from local repetitions or structural incoherence.

To learn the latent prior distribution, a Diffusion Transformer (DiT) is trained using a variance-preserving noise schedule parameterized by $\text{logSNR}(t) = -d \log \tan(\pi t / 2)$ with $d = 10$. This concentrates diffusion timesteps heavily toward high-noise regimes, directly addressing the sharp, discrete boundaries that emerge when natural language representations are projected into continuous space.

**3. MeanFlow Latent Trajectory Distillation: Achieving Few-Step Generation with Velocity Alignment**

While continuous latent guidance reduces the required discrete decoding steps, solving continuous diffusion with an ODE solver over $N_{\text{cont}} = 200$ steps introduces substantial computational overhead (over 111% of discrete decoding runtime when $N_{\text{disc}} = 64$). To eliminate this bottleneck, DiLaDiff distills the probability-flow ODE using MeanFlow. Instead of predicting instantaneous velocity $\mathbf{v}(\mathbf{z}_t, t)$, the student network $\mathbf{u}_\eta(\mathbf{z}_t, t, r)$ learns the average velocity across arbitrary intervals $[r, t]$:
$$
\mathbf{u}(\mathbf{z}_t, t, r) := \frac{1}{t-r} \int_{r}^{t} \mathrm{d}\mathbf{z}_\tau
$$
As $r \to t$, the average velocity coincides with instantaneous velocity $\mathbf{v}_\psi(\mathbf{z}_t, t)$. For coarse sampling grids ($r < t$), the student optimizes the MeanFlow objective:
$$
\mathcal{L}_{\text{MeanFlow}}(\eta) = \mathbb{E}\left[\|\mathbf{u}_\eta(\mathbf{z}_t, t, r) - \text{stopgrad}(\mathbf{u}_{\text{tgt}})\|_2^2\right], \quad \mathbf{u}_{\text{tgt}} = \mathbf{v}_\psi(\mathbf{z}_t, t) - (t-r)\left(\mathbf{v}_\psi(\mathbf{z}_t, t)\partial_{\mathbf{z}}\mathbf{u}_\eta + \partial_t \mathbf{u}_\eta\right)
$$
The tangent correction term is computed via efficient Jacobian-vector products (JVP). To retain the vital self-conditioning mechanism of the teacher without extra network branches, the authors derive an exact affine mapping $\Phi(\mathbf{v}, t)$ that maps instantaneous velocity back to clean data. In inference, DiLaDiff requires only $N_{\text{cont}} = 5$ steps (10 NFEs including self-conditioning), slashing latent diffusion runtime overhead to merely 5% while closely preserving teacher quality.

### Loss & Training
The pipeline is trained in three modular phases:
1. **Auto-Encoder Fine-Tuning**: Initialized from pre-trained MDLM with frozen token embeddings; trained on 16 NVIDIA H100 GPUs for 200k steps (batch size 512, learning rate 5e-5) using cross-entropy with a constant ELBO weight of $-1$ to minimize variance.
2. **LaDiff Continuous Prior Training**: Auto-encoder frozen; DiT prior trained on 8 NVIDIA H100 GPUs for 500k steps (batch size 512, learning rate 2e-4) with $d=10$ tanh-logSNR noise schedule and 50% random self-conditioning.
3. **DiLaDiff MeanFlow Distillation**: LaDiff teacher frozen; distilled on 16 NVIDIA H100 GPUs for 25k steps (batch size 2048, learning rate 5e-5) with 25% flow-matching regularization ($r=t$), loss normalization factor 5, and a 10k-step linear warmup on the tangent term.

## Key Experimental Results

### Main Results
Evaluated on the OpenWebText benchmark (sequence length $L=1024$, vocabulary size 30,522). Generative perplexity (GenPPL) and MAUVE are evaluated using GPT2-Large against official MDLM and DUO baselines.

| Model | Continuous Steps $N_{\text{cont}}$ | Discrete Steps $N_{\text{disc}}$ | GenPPL (↓) | Token Entropy (↑) | MAUVE (↑) | Relative Speedup vs MDLM |
|---|---|---|---|---|---|---|
| MDLM (Official) | – | 1024 | 104.5 | 5.63 | – | 1.0× |
| DUO (Official) | – | 1024 | 71.7 | 5.22 | – | 1.0× |
| MDLM (Ours) | – | 1024 | 90.5 | 5.50 | 0.74 | 1.0× |
| **LaDiff (Full)** | 200 | 1024 | 62.9 | 5.40 | **0.82** | 0.93× |
| **LaDiff ($\zeta=0.7$)** | 200 | 1024 | **47.8** | 5.26 | – | 0.93× |
| MDLM (Fast) | – | 64 | 120+ | – | 0.62 | 16.0× |
| **LaDiff (Fast)** | 200 | 64 | 68.3 | – | 0.81 | 7.0× |
| **DiLaDiff (Distilled)** | 5 (10 NFE) | 64 | 108.7 (76.3@$\zeta=0.7$) | 5.39 | **0.79** | **15.2×** |

Wall-time computational overhead on an NVIDIA RTX 6000 Pro Blackwell GPU (Batch Size = 32):
- At $N_{\text{disc}} = 1024$, LaDiff ($N_{\text{cont}} = 200$) incurs an overhead of **7.0%** of discrete decoding time.
- At $N_{\text{disc}} = 64$, un-distilled LaDiff ($N_{\text{cont}} = 200$) continuous diffusion overhead reaches **111.6%**, turning continuous sampling into the primary bottleneck.
- Under DiLaDiff ($N_{\text{cont}} = 5$), continuous diffusion overhead drops down to **5.0%**, making latent generation practically instantaneous.

### Ablation Study
Effect of auto-encoder regularization and network capacity on reconstruction and generation ($N_{\text{cont}}=200, N_{\text{disc}}=1024$, compression ratio 2×):

| Configuration | Regularization Setup | Reconstruct PPL (↓) | Recovery % (↑) | GenPPL (↓) | MAUVE (↑) | Note |
|---|---|---|---|---|---|---|
| **LaDiff (Default)** | $\sigma=0.5, p_{\text{mask}}=0.7, p_{\text{drop}}=75\%$ | $\le 3.25$ | 69.4% | **62.9** | **0.82** | Smoothest latent space; best generation |
| MildAug | $\sigma=0.4, p_{\text{mask}}=0.5, p_{\text{drop}}=75\%$ | $\le 2.25$ | 75.2% | 100.1 | 0.71 | Weaker regularization degrades diffusion fit |
| SoftAug | $\sigma=0.3, p_{\text{mask}}=0.3, p_{\text{drop}}=75\%$ | $\le 1.92$ | 81.1% | 98.5 | 0.24 | Diffusion prior fails to learn; MAUVE collapses |
| Dropout-50% | $\sigma=0.5, p_{\text{mask}}=0.7, p_{\text{drop}}=50\%$ | $\le 1.21$ | 92.2% | 101.5 | 0.21 | Decoder overfits latent; diversity collapses |
| BigEnc (6 layers) | Encoder depth (2 $\to$ 6 layers) | $\le 2.88$ | 76.7% | 65.1 | 0.78 | Parameter increase yields marginal gains |
| BigDec (3 cross-attn) | Cross-attn depth (1 $\to$ 3 layers) | $\le 3.01$ | 75.6% | 64.5 | 0.80 | Single cross-attention layer is sufficient |

### Key Findings
- **Sharp Inversion Between Reconstruction and Generation Quality**: Configurations achieving the highest recovery rates (92.2%) and lowest reconstruction PPL (1.21) exhibited severe generative failure (MAUVE 0.21). Heavy masking, noise injection, and 75% latent dropout are indispensable for shaping a compact, smooth latent manifold learnable by diffusion.
- **Robust Temperature Scaling**: When reducing decoding temperature to $\zeta=0.7$, LaDiff improves GenPPL from 62.9 to 47.8 while maintaining high token entropy (5.40 to 5.26), demonstrating that sentence-level semantics and diversity are governed by the latent variable. In contrast, MDLM collapses into degenerate repetitions under lower temperatures.
- **Noise Schedule Warp Towards High Noise**: Grid search indicates that $d=10$ in the tanh-logSNR schedule consistently outperforms standard schedules. This confirms that jumping across discrete textual clusters in continuous space requires allocating most diffusion steps to high noise levels.

## Highlights & Insights
- **Zero-Conv Gated Cross-Attention**: Wrapping new cross-attention conditioning layers in zero-initialized convolutions ensures that the pre-trained MDLM decoder initially passes features unaffected, preventing destabilization of pre-trained discrete capabilities.
- **Bypassing Discrete Distillation Bottlenecks via Continuous ODEs**: Distilling discrete Markov jump processes directly is notoriously difficult; DiLaDiff shifts the distillation burden entirely to the continuous latent space where well-behaved ODE flows enable rapid few-step MeanFlow distillation.
- **Closed-Form Self-Conditioning Inversion**: By deriving an explicit algebraic link $\Phi(\mathbf{v}, t)$ mapping instantaneous velocity to clean data, student self-conditioning is enabled without requiring dedicated auxiliary prediction networks.

## Limitations & Future Work
- **Undistilled Discrete Decoder**: Distillation is applied exclusively to the latent diffusion component ($N_{\text{cont}}$ from 200 to 5); the discrete decoder still runs 32–64 steps, leaving a performance gap in extreme few-step regimes ($N_{\text{disc}} \le 16$) compared to specialized discrete distillation methods like DUO+DCD.
- **Residual Teacher-Student Gap**: While DiLaDiff matches MAUVE closely (0.79 vs 0.81), a gap remains in GenPPL (108.7 vs 62.9), suggesting that few-step ODE distillation on text manifolds requires further refinement.
- **Heuristic Regularization Hyperparameters**: The augmentation recipe for auto-encoder training currently relies on empirical grid search rather than formal theoretical bounds linking token geometry to latent diffusion convergence.

## Related Work & Insights
- **vs MDLM / DUO (Discrete Diffusion Baselines)**: Pure discrete models suffer from severe degradation under few decoding steps due to the factorized posterior assumption; DiLaDiff injects continuous latent guidance to enable coherent parallel decoding with a 7× speedup.
- **vs Cosmos / LangFlow (Continuous Text Diffusion)**: Pure continuous models concentrate all generative complexity in continuous embeddings, suffering from decoding rounding errors; DiLaDiff uses continuous diffusion solely for global semantic planning while delegating token realization to a discrete decoder.
- **vs Xie et al. (VAE-MDLM)**: Prior hybrid models rely on standard Gaussian priors or KL divergence (often suffering posterior collapse); DiLaDiff demonstrates that combining heavy heuristic regularization with an independently trained diffusion prior and MeanFlow distillation yields superior stability and generation fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering successful ODE trajectory distillation on contextual text latent spaces with a clean hybrid design]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across reconstruction, generation, entropy, latency profiling, and ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical formulation, clear logical progression, and well-structured empirical validation]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical and theoretically grounded blueprint for breaking the latency bottleneck in non-autoregressive diffusion language models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] IDLM: Inverse-distilled Diffusion Language Models](../../ICML2026/model_compression/idlm_inverse-distilled_diffusion_language_models.md)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)
- [\[ACL 2026\] Latent-Condensed Transformer for Efficient Long Context Modeling](../../ACL2026/model_compression/latent-condensed_transformer_for_efficient_long_context_modeling.md)
- [\[NeurIPS 2026\] Rethinking Dataset Distillation for Classification: Do Distilled Sets Outperform Coresets?](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_dataset_distillation_for_classification_do_distilled_sets_outperform_/)
- [\[NeurIPS 2026\] Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR](rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self.md)

</div>

<!-- RELATED:END -->
