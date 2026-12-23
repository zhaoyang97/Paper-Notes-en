---
title: >-
  [Paper Note] Tadpole: Autoencoders as Foundation Models for 3D PDEs with Online Learning
description: >-
  [NeurIPS 2026][Self-Supervised Learning][PDE Foundation Model] An online autoencoding foundation model framework for 3D PDEs that bypasses storage bottlenecks via GPU spectral solvers and achieves state-of-the-art dynamics modeling via Tadpole-DFT.
tags:
  - NeurIPS 2026
  - Self-Supervised Learning
  - PDE Foundation Model
  - 3D PDEs
  - Parameter-Efficient Fine-Tuning
date: 2026-10-30
content_hash: 7b3e1c9d2a4f8e05
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning/) for clean math rendering, diagrams, and cross-venue search.

# Tadpole: Autoencoders as Foundation Models for 3D PDEs with Online Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15284](https://arxiv.org/abs/2605.15284)  
**OpenReview**: [https://openreview.net/forum?id=sfkDy7Tri4](https://openreview.net/forum?id=sfkDy7Tri4)  
**Code**: [https://github.com/tum-pbs/tadpole](https://github.com/tum-pbs/tadpole)  
**Area**: Self-Supervised Learning  
**Keywords**: PDE foundation models, self-supervised autoencoders, online data generation, parameter-efficient fine-tuning, 3D physical fields  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning/](https://en.papernotes.org/NeurIPS2026/self_supervised/tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning/)  

## TL;DR
Tadpole introduces a self-supervised 3D PDE foundation model pre-trained as an autoencoder via an online GPU pseudo-spectral simulation pipeline that completely bypasses storage and I/O bottlenecks; combined with Tadpole-DFT (re-introduced skip connections, latent transformation, and LoRA), it outperforms massive dynamics-pre-trained foundation models in temporal rollout with a fraction of trainable parameters.

## Background & Motivation
Partial Differential Equation (PDE) foundation models represent a transformative paradigm in scientific machine learning, holding the promise of generalizable, transferable representations across heterogeneous physical systems. However, the prevailing foundation model blueprint exclusively relies on dynamics pre-training—learning one-step temporal mappings from past states to future states across massive precomputed trajectory libraries. When scaling this paradigm to complex three-dimensional physical phenomena (e.g., isotropic turbulence, atmospheric dynamics, magnetohydrodynamics), researchers face an insurmountable storage and I/O wall: precomputing, persisting, reading, and transmitting hundreds of terabytes of 3D volumetric trajectories severely bottlenecks HPC training throughput and artificially restricts the diversity of training systems.

Beneath the practical data bottlenecks lies a deeper structural dilemma in learning targets. Pre-training on chaotic temporal dynamics forces neural networks to memorize high-dimensional, trajectory-specific vector fields governed by sensitive physical parameters and boundary constraints, resulting in brittle representations that fail under zero-shot transfer or Parameter-Efficient Fine-Tuning (PEFT) and collapse to expensive Full-Parameter Fine-Tuning (FPFT). Furthermore, purely dynamics-oriented pre-training fails to endow models with multi-task versatility, preventing natural extensions to generative modeling or inverse spatial reconstruction. From a geometric manifold perspective, admissible PDE solutions $\mathbf{u} \in \mathcal{M}$ are inherently concentrated near low-dimensional, smooth submanifolds due to differential operator constraints; learning the coordinate chart of the manifold via reconstruction autoencoding is mathematically simpler, more regular, and far more generalizable than capturing non-linear tangent flows and perturbational restoring fields.

To eliminate the I/O storage bottleneck and transcend brittle dynamics memorization, this paper introduces a foundation model framework that decouples manifold representation learning from temporal dynamics fine-tuning. **Core idea: abandon offline trajectory dynamics pre-training in favor of an online GPU pseudo-spectral simulation pipeline that trains single-channel 3D PDE spatial crops via self-supervised VAE reconstruction, and subsequently solves temporal dynamics downstream through Tadpole-DFT by combining cross-variable latent transformations, re-introduced zero-initialized skip connections, and LoRA.**

## Method

### Overall Architecture
Tadpole consists of two interdependent phases: online self-supervised geometric pre-training and downstream multi-task adaptation. During pre-training, a decoupled client-server architecture employs GPU pseudo-spectral solvers in an infinite loop across diverse 3D PDE families; simulation frames are pre-cropped and streamed asynchronously into training pipelines via a multi-stage FIFO/MFU buffering mechanism without ever touching local disks. The Tadpole backbone—adapted from P3D with hybrid 3D convolutions and local-window Transformer bottlenecks—encodes single-channel 3D spatial crops into compact latent Gaussian distributions and reconstructs original physical fields under an adversarial VAE objective. In downstream dynamics tasks, Tadpole-DFT freezes the pre-trained weights, aggregates multi-variable latents through a lightweight Transformer sub-network, re-establishes scaled encoder-decoder skip connections, and adapts spatial representations via LoRA.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D Physical State Input u_t<br/>Single-channel spatial crops [B*C, 1, H, H, H]"] --> B["Stage 1: Multi-stage Buffered Online Simulation & Channel Decoupling<br/>GPU pseudo-spectral solvers + FIFO/MFU queues"]
    B --> C["Stage 2: Single-Channel Spatial Manifold Autoencoding<br/>P3D backbone extracts compact Gaussian latent z_t"]
    C --> D["Stage 3: Tadpole-DFT Dynamics Adaptation<br/>Cross-variable latent sub-network S + Scaled skips + LoRA"]
    D --> E["Spatiotemporal Rollout u_{t+Δt}<br/>or Latent Flow Matching / Zero-shot Reconstruction"]
```

### Key Designs

**1. Multi-Stage Buffered Online Simulation & Channel Decoupling: Bypassing the 3D Storage Wall and Aligning Heterogeneous State Variables**

Static 3D dataset generation is fundamentally throttled by storage limits and disk I/O bandwidth, while varying channel counts across physical systems (e.g., 3-velocity vector fields, scalar fields, 10-channel MHD systems) complicate standard mini-batching. Tadpole resolves this via an on-the-fly simulation and streaming framework: a dedicated server GPU runs high-precision FFT-based pseudo-spectral solvers with Exponential Time Differencing Runge-Kutta (ETDRK) integration schemes, pre-crops outputs to an intermediate resolution ($96^3$), and pushes frames into an asynchronous FIFO transmission queue. Training GPUs consume frames into staging mailboxes and maintain a local cache managed by a Most-Frequently-Used (MFU) replacement policy, entirely overlapping simulation and communication with neural computation. Crucially, multi-variable physical states $[B, C, X, Y, Z]$ have their channel dimensions collapsed into the batch dimension, yielding uniform single-channel crops $[B \times C, 1, 64, 64, 64]$. This decoupling eliminates channel-dimension discrepancies, circumvents artificial periodic boundary assumptions on local crops, and forces the model to learn generic, localized differential geometric primitives.

**2. Single-Channel Spatial Manifold Autoencoding: Learning Smooth Coordinate Charts of the Solution Manifold**

To prevent the model from overfitting to erratic temporal evolutions, Tadpole anchors representation learning in self-supervised reconstruction of the solution manifold $\mathcal{M}$. Built upon the P3D backbone, the model combines convolutional layers with a Transformer bottleneck, retaining continuous translation equivariance so that inputs of arbitrary spatial dimensions can be processed seamlessly at inference time. All equation-specific conditioning embeddings and encoder-decoder skip connections are deliberately eliminated during pre-training, compelling the bottleneck to encapsulate all requisite multi-scale geometric information. The encoder maps input crop $\mathbf{u}_t$ to diagonal Gaussian parameters $(\boldsymbol{\mu}_t, \log \boldsymbol{\sigma}_t^2)$, from which latent vector $\mathbf{z}_t \sim \mathcal{N}(\boldsymbol{\mu}_t, \boldsymbol{\Sigma}_t)$ is sampled and decoded by $\mathcal{D}$. Guided by patch-based adversarial discriminator $\mathcal{A}$, the latent space is trained to construct sharp, high-fidelity representations of spatial gradients, shock waves, and multi-scale turbulent vortex structures across disparate physical systems.

**3. Tadpole-DFT Dynamics Adaptation: Unifying Latent Transformations, Dynamic Skip Restoration, and LoRA**

While pre-trained autoencoder representations capture spatial geometries exquisitely, directly performing temporal rollouts within a strictly compressed latent space causes rapid divergence and structural loss. Tadpole-DFT introduces a parameter-efficient adaptation pipeline: full spatial domains are processed without spatial cropping via convolutional equivariance, and multi-channel latents are concatenated along the feature dimension to feed a lightweight Transformer sub-network $\mathcal{S}$ modeling non-linear cross-variable interactions in residual form:

$$\mathbf{z}_{t+\Delta t} = \mathbf{z}_t + \mathcal{S}(\mathbf{z}_t)$$

Simultaneously, the original U-Net-style multi-scale skip connections between encoder and decoder are re-established, modulated by zero-initialized trainable scalar scale factors $\gamma$. This ensures that at the start of fine-tuning the model functions as an identity autoencoder, gradually allowing high-resolution spatial details to flow directly into the decoder as training proceeds. Finally, Low-Rank Adaptation (LoRA) matrices $\Delta W = A B$ (rank $r \ll \min(d, k)$) are injected into the frozen backbone projections. Tadpole-DFT adapts to full spatiotemporal rollouts updating less than 20% of parameters, preserving foundational geometric features while achieving rapid, stable dynamics convergence.

### Loss & Training
Pre-training employs a combined Variational Autoencoder and Generative Adversarial Network (VAE-GAN) objective, jointly optimizing generator parameters and hinge-loss discriminator $\mathcal{A}$:

$$\mathcal{L}_{\mathrm{VAE}} = \mathbb{E}_{p_{\mathcal{E}}(\mathbf{z}_t|\mathbf{u}_t)} \left[ - \log p_{\mathcal{D}}(\mathbf{u}_t|\mathbf{z}_t) \right] + \lambda_{\mathrm{KL}} D_{\mathrm{KL}}\left(p_{\mathcal{E}}(\mathbf{z}_t|\mathbf{u}_t) \,\Vert\, q(\mathbf{z}_t)\right) - \lambda_{\mathcal{A}} \mathbb{E}_{p_{\mathcal{E}}(\mathbf{z}_t|\mathbf{u}_t)}\left[\mathcal{A}(\mathcal{D}(\mathbf{z}_t))\right]$$

$$\mathcal{L}_{\mathrm{Dis}} = \mathbb{E}_{p(\mathbf{u}_t)}\left[\max(0, 1 - \mathcal{A}(\mathbf{u}_t))\right] + \mathbb{E}_{p_{\mathcal{E}}(\mathbf{z}_t|\mathbf{u}_t)}\left[\max(0, 1 + \mathcal{A}(\mathcal{D}(\mathbf{z}_t)))\right]$$

with $\lambda_{\mathrm{KL}} = 10^{-6}$ and an adaptive gradient-based scale $\lambda_{\mathcal{A}} \le 10^{-4}$ activated only after the L2 reconstruction error drops below $0.001$. Training utilizes AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-15}$) with bf16 mixed precision and step-decay learning rate schedulers. In downstream dynamics fine-tuning, the objective transitions to Normalized Root Mean Square Error (NRMSE) on state predictions, and LoRA matrices are folded back into the backbone weights post-training for zero-overhead deployment. For generative modeling, a flow matching vector field regression objective is trained directly on frozen latent representations $\mathbf{z}_t$.

## Key Experimental Results

### Main Results
The framework is evaluated across challenging 3D cropped non-periodic benchmarks ($128^3$ grids): isotropic turbulence (Iso) and turbulent boundary layer (TBL). Performance is quantified using 10-step autoregressive rollout enstrophy-spectrum relative error $\mathrm{NRMSE}^{\mathrm{ES}}$ and pixel-space NRMSE.

| Dataset / Task | Metric | Ours (Tadpole-B-LoRA-32) | Prev. SOTA / Foundation Baselines | Gain / Comparison Notes |
|---|---|---|---|---|
| **TBL Dynamics Rollout** | 10-step avg $\mathrm{NRMSE}^{\mathrm{ES}} (\times 10^{-2}) \downarrow$ | **3.37** (6.5M trainable) | 4.96 (Walrus, 1300M)<br/>13.26 (MorphNet-S, 32.8M)<br/>16.63 (DPOT-S, 49.5M) | **32.1% error reduction** vs. 200× larger Walrus; significantly outperforms DPOT and MorphNet |
| **TBL Dynamics Rollout** | 1-step prediction $\mathrm{NRMSE} (\times 10^{-2}) \downarrow$ | **0.41** (6.5M trainable) | 0.49 (Walrus, 1300M)<br/>0.95 (MorphNet-S, 32.8M)<br/>1.01 (DPOT-S, 49.5M) | **16.3% lower error** with only 0.5% of Walrus's trainable parameter budget |
| **Iso Dynamics Rollout** | 10-step avg $\mathrm{NRMSE}^{\mathrm{ES}} (\times 10^{-2}) \downarrow$ | **18.89** (6.5M trainable) | 13.28 (Walrus*, 1300M)<br/>33.56 (AFNO, 64.1M)<br/>41.64 (Swin3D, 50.3M) | Second only to Walrus* (which had Iso in pre-training data); vastly surpasses all from-scratch baselines |
| **TCF Generative Modeling** | Distribution dist $\chi^2_{\mathrm{PQM}} (\times 10^{-2}) \downarrow$ | **181.7** (FPFT) / **256.5** (LoRA-32) | 395.5 (UNetGenCFD, 100M)<br/>373.9 (AFNO, 64.1M)<br/>1775.7 (Scratch, 12.3M) | **54.1% distributional improvement** over pixel diffusion models while running **183× faster** |
| **Iso Zero-Shot Recon** | Full-field $\mathrm{NRMSE} (\times 10^{-2}) \downarrow$ | **3.23** (Tadpole-B Zero-Shot) | 7.17 (From Scratch, 38.1M) | Zero-shot transfer on unseen $1024^3$ field outperforms a model trained from scratch directly on the target |

### Ablation Study
Ablations on the TBL dynamics benchmark isolate the individual contributions of Tadpole-DFT components, parameter budgets, and pre-training diversity.

| Config | 10-step avg $\mathrm{NRMSE}^{\mathrm{ES}} (\times 10^{-2}) \downarrow$ | Trainable Params | Note |
|---|---|---|---|
| **Tadpole-DFT (Full, LoRA-64)** | **2.64** | 9.3M | Best performance; 49% error reduction vs. training from scratch |
| **Tadpole-DFT (Full, LoRA-32)** | 3.37 | 6.5M | Default balanced configuration; solidly beats Walrus |
| **Tadpole-DFT (LoRA-16)** | 5.05 | 5.1M | Minimal rank adaptation; still beats scratch and FPFT |
| **From Scratch** | 5.18 | 41.6M | Full model trained without pre-trained representation initialization |
| **Tadpole-B-FPFT** | 5.81 | 41.6M | Full-parameter fine-tuning collapses pre-trained manifold geometry |
| **Ablation: w/o Latent Sub-network $\mathcal{S}$** | 13.48 (4× 1-step degradation) | 4.1M | Fails to capture non-linear inter-variable cross-coupling |
| **Ablation: w/o Re-introduced Skips** | 10.53 (68% 1-step degradation) | 6.5M | Loses fine-grained spatial high-frequency details |
| **Ablation: Backbone Frozen w/o LoRA** | 8.92 | 2.4M | Inadequate backbone adaptation to incoming skip signals |
| **Pure Latent Dynamics** | 69.12 | 7.4M | Unconstrained error propagation in low-dimensional latent space |

### Key Findings
- **PEFT Beats Full-Parameter Fine-Tuning**: On dynamics downstream adaptation, Tadpole-B-FPFT yields a 10-step error of 5.81, notably inferior to LoRA-32 (3.37). Because the autoencoder was pre-trained without explicit temporal dynamics, updating all weights disrupts pre-trained manifold representations, whereas LoRA cleanly preserves spatial geometry while smoothly integrating temporal transitions.
- **Pure Latent Dynamics Inevitably Diverges**: Restricting autoregressive dynamics to the latent space causes errors to compound severely (69.12 error on TBL). Reintroducing scaled skip connections bypasses high-frequency spatial multi-scale features to the decoder, slashing single-step rollout error by 68% at virtually zero extra parameter cost.
- **Diversity Flywheel in Online Synthesis**: Increasing the variety of PDE systems during pre-training (from 1 equation up to 7 distinct non-linear systems) yields consistent monotonic improvements in downstream zero-shot transfer, proving that learning broad manifold geometries is essential to generalization.

## Highlights & Insights
- **Challenging the Offline Dynamics Paradigm**: Proves that scientific foundation models do not require massive offline trajectory pre-training; single-channel self-supervised autoencoding on synthetic data imparts rich geometric priors that transfer superiorly to temporal dynamics.
- **Overcoming the 3D Storage Wall via On-the-Fly Synthesis**: Combining GPU pseudo-spectral solvers with a multi-stage FIFO/MFU queue enables streaming the equivalent of over 200 TB of training data with zero disk footprint and seamless throughput scaling.
- **Tadpole-DFT as an Elegant Scientific PEFT Blueprint**: Re-established skip connections with zero-initialized scaling, coupled with latent channel mixing and LoRA, provide a robust, generalizable template for adapting static representation models to spatiotemporal dynamics.

## Limitations & Future Work
- **Regular Grid Restriction**: The current framework relies on Cartesian grids and Fourier-based spectral solvers, limiting direct application to irregular geometries or unstructured polyhedral meshes.
- **Long-Horizon Rollout Dissipation**: While accurate over 10 autoregressive steps, rollout over hundreds of steps in strongly chaotic regimes faces spectral energy drift and error accumulation.
- **Future Directions**: Promising extensions include coupling with differentiable solvers, extending representations to unstructured meshes via geometric deep learning, and employing active learning to steer synthetic parameter sampling.

## Related Work & Insights
- **vs. Walrus / DPOT / MORPH**: Existing 3D PDE foundation models mandate huge precomputed temporal datasets and full-parameter fine-tuning. Tadpole proves that geometric autoencoding provides superior transfer priors, beating the 1.3B-parameter Walrus on TBL dynamics with 0.5% of its trainable parameter count.
- **vs. Latent Dynamics Networks**: Traditional latent models use encoders as static dimensionality reduction tools and roll out purely in latent space, incurring fatal high-frequency drift; Tadpole-DFT overcomes this through learnable multi-scale skip connections that bypass fine spatial information to the output.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering synthetic online autoencoding for 3D PDE foundation models with the novel Tadpole-DFT fine-tuning strategy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation up to $1024^3$ resolution across zero-shot reconstruction, dynamics forecasting, and generative modeling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual structure connecting differential manifold theory, computational throughput, and empirical benchmarks.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful, storage-free paradigm for scaling scientific machine learning to extreme 3D dimensions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] TALO: Pushing 3D Vision Foundation Models Towards Globally Consistent Online Reconstruction](../../CVPR2026/self_supervised/talo_pushing_3d_vision_foundation_models_towards_globally_consistent_online_reco.md)
- [\[NeurIPS 2026\] Can 4D Foundation Models Remember?](https://en.papernotes.org/NeurIPS2026/self_supervised/can_4d_foundation_models_remember/)
- [\[NeurIPS 2026\] CanViT: Toward Active-Vision Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/canvit_toward_active_vision_foundation_models/)
- [\[NeurIPS 2026\] Understanding the Surprising Generalization Properties of Tabular Foundation Models](understanding_the_surprising_generalization_properties.md)
- [\[NeurIPS 2026\] OpenMHC: Accelerating the Science of Wearable Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/openmhc_accelerating_the_science_of_wearable_foundation_models/)

</div>

<!-- RELATED:END -->
