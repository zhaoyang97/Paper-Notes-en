---
title: >-
  [Paper Note] Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization
description: >-
  [NeurIPS 2026][computational_biology][Protein Diffusion Models] EmbedOpt introduces inference-time steering of protein diffusion models by optimizing conditional embeddings under a surrogate reward, enabling robust structure determination across wide hyperparameter ranges.
tags:
  - Computational Biology
  - computational_biology
  - Protein Diffusion Models
  - Inference-Time Steering
  - Cryo-EM Map Fitting
date: 2026-10-27
content_hash: 200d92da569b1270
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz/) for clean math rendering, diagrams, and cross-venue search.

# Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2602.05285](https://arxiv.org/abs/2602.05285)  
**OpenReview**: [https://openreview.net/forum?id=DUpxIDDWMK](https://openreview.net/forum?id=DUpxIDDWMK)  
**Code**: [https://github.com/rs-station/embedopt](https://github.com/rs-station/embedopt)  
**Area**: Computational Biology  
**Keywords**: Protein Diffusion Models, Inference-Time Steering, Embedding Optimization, Cryo-EM Map Fitting, Bayesian Posterior Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz/](https://en.papernotes.org/NeurIPS2026/computational_biology/robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz/)  

## TL;DR
Addressing the instability and geometric distortions of coordinate-space posterior sampling in low-density prior regimes, EmbedOpt directly optimizes conditional sequence and pair embeddings at inference time, delivering hyperparameter robustness across two orders of magnitude and a 4x reduction in diffusion steps.

## Background & Motivation
Biomolecules are dynamic macromolecular machines whose conformational transitions govern their biological functions. Accurately determining relevant three-dimensional conformational states from experimental measurements—such as cryo-electron microscopy (cryo-EM) density maps or residue-residue distance restraints—is a central inverse problem in structural biophysics. Classical approaches relying on physics-based force fields and maximum entropy principles require extensive manual intervention and computationally prohibitive sampling. The emergence of pretrained biomolecular diffusion models, such as AlphaFold 3 and Boltz-1, offers a powerful data-driven structural prior, enabling inverse problems to be framed naturally as Bayesian posterior inference conditioned on sequence information.

However, standard inference-time algorithms such as Diffusion Posterior Sampling (DPS) operate under a fixed structural prior by applying experimental likelihood gradients directly to noisy atomic coordinates. When the experimentally targeted conformation lies in a low-density region of the pretrained model—such as in alternative functional states or large-scale domain rearrangements—coordinate-based guidance requires aggressive likelihood upweighting. This delicate balance frequently destabilizes the denoising trajectory, resulting in severe stereochemical violations, distorted local geometries, and extreme hyperparameter sensitivity.

This paper tackles the challenge from a fundamentally new perspective: rather than applying fragile coordinate-level perturbations under a rigid prior, one can exploit the rich coevolutionary and spatial interactions encoded in the conditioning embeddings to directly reshape the structural prior itself. **The core idea is to introduce EmbedOpt, an inference-time steering framework that optimizes the conditional single and pair embeddings via single-step gradient ascent on a surrogate experimental reward, smoothly warping the structural prior to match experimental constraints while inherently preserving physical realism.**

## Method

### Overall Architecture
EmbedOpt is built upon conditional protein diffusion backbones, specifically exemplified by AlphaFold 3-style architectures (such as Protenix). The model takes as input an amino acid sequence and multiple sequence alignments (MSAs), which are processed into an initial single residue embedding $s$ and a residue pair embedding $z$, collectively forming the conditional embedding $c = \{s, z\}$. Given an experimental measurement $y$ and an associated differentiable reward function $R(\hat{x}_0) \propto \log p(y \mid \hat{x}_0)$, EmbedOpt initializes $c_T = c$ and iteratively refines both the coordinates and the conditioning embeddings along the reverse diffusion trajectory.

The end-to-end sampling and optimization flow is shown below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    InCoords["Noisy coordinates x_t<br/>& conditional embedding c_t"] --> Pred["Denoised structure prediction<br/>x^0 = x^theta(x_t, c_t, sigma_t)"]
    Pred --> RewGrad["Differentiable reward evaluation<br/>& embedding gradient backprop"]
    RewGrad --> RMSNorm["RMS gradient normalization<br/>& single-step ascent to c_{t-1}"]
    RMSNorm --> CondUpdate["Diffusion coordinate step<br/>under updated prior to x_{t-1}"]
    CondUpdate --> Out["Relaxed atomic structure x_0<br/>high reward & valid stereochemistry"]
```

### Key Designs

**1. Dynamic conditional embedding optimization via surrogate reward: avoiding full trajectory unrolling**

Directly optimizing the oracle objective $\max_c R(x_0(x_T, c))$ requires backpropagating through the entire stochastic diffusion ODE trajectory, which is both memory-prohibitive and numerically unstable. EmbedOpt overcomes this bottleneck by defining a time-local surrogate reward $F(x_t, c_t, \sigma_t) := R(\hat{x}_\theta(x_t, c_t, \sigma_t))$, evaluating the experimental reward directly on the Tweedie denoised estimate $\hat{x}_0$ at each step. At every reverse diffusion step, EmbedOpt performs a single gradient ascent step with respect to $c_t$ using $g_{c_t} = \nabla_{c_t} R(\hat{x}_0)$. This lightweight update dynamically shifts the structural preferences of the generative prior toward high-reward experimental regimes without altering model parameters.

**2. Decoupled RMS gradient normalization: stabilizing multi-scale embedding updates**

In AlphaFold 3-style models, the single embedding $s \in \mathbb{R}^{N_{\text{res}} \times C_s}$ and pair embedding $z \in \mathbb{R}^{N_{\text{res}} \times N_{\text{res}} \times C_z}$ exhibit vastly different tensor dimensions and gradient magnitudes. Direct updates using an unscaled learning rate lead to unbalanced updates or gradient explosion. EmbedOpt resolves this by normalizing the gradients of single and pair embeddings separately by their respective root mean squared (RMS) norms:

$$\bar{g}_{s_t} = \frac{\nabla_{s_t} R(\hat{x}_0)}{\sqrt{\frac{1}{d_s} \sum_{i=1}^{d_s} (\nabla_{s_t} R(\hat{x}_0)_i)^2}}, \quad \bar{g}_{z_t} = \frac{\nabla_{z_t} R(\hat{x}_0)}{\sqrt{\frac{1}{d_z} \sum_{i=1}^{d_z} (\nabla_{z_t} R(\hat{x}_0)_i)^2}}$$

Both embeddings are then updated with a unified constant base learning rate $\alpha$: $s_{t-1} = s_t + \alpha \bar{g}_{s_t}$ and $z_{t-1} = z_t + \alpha \bar{g}_{z_t}$. This eliminates the need for delicate heuristic learning rate schedules across different targets and experimental modalities.

**3. Trust-region monotonicity guarantee and geometric preconditioning: theoretical foundation of robustness**

While standard DPS couples coordinate guidance to the denoiser Jacobian $J_{x_t}^\top \nabla_{\hat{x}_0} R(\hat{x}_0)$, EmbedOpt's update can be approximated via first-order Taylor expansion as preconditioning the coordinate step with $J_{c_t} J_{c_t}^\top \nabla_{\hat{x}_0} R(\hat{x}_0)$. This ensures that coordinate shifts remain aligned with the reward gradient while their magnitude and anisotropy are regularized by the intrinsic geometry of the embedding manifold. Furthermore, theoretical analysis (Propositions 1 and 2) proves that under local smoothness and boundedness assumptions, choosing a learning rate $\alpha_t \le \alpha_{\max}$ and step size $\Delta \sigma_t \le \Delta_{\max}$ guarantees that the surrogate reward is strictly non-decreasing:

$$F(x_{t-1}, c_{t-1}, \sigma_{t-1}) \ge F(x_t, c_t, \sigma_t) + \frac{\alpha_t}{2} \|g_{c_t}\|^2 - \Delta \sigma_t \left[ \frac{G_x}{\sigma_t} \|\hat{x}_\theta(x_t, c_{t-1}, \sigma_t) - x_t\| + G_\sigma \right]$$

This trust-region behavior explains EmbedOpt's smooth, monotonic optimization curves and its resilience against destabilizing gradient perturbations.

### Loss & Training
EmbedOpt is a training-free inference-time framework that requires zero parameter fine-tuning. It natively supports stochastic sampling schedules (such as Karras et al. noise amplification and step scale $\eta = 1.5$ in AlphaFold 3 and Protenix). After the reverse diffusion trajectory completes, the generated all-atom structures undergo local energy minimization under the classical AMBER force field via OpenMM, which polishes steric clashes while preserving the acquired experimental agreement.

## Key Experimental Results

### Main Results
EmbedOpt was evaluated on a synthetic cryo-EM map benchmark (77 diverse protein systems at 5.0 Å resolution modeled via SFC_Torch), a real experimental cryo-EM benchmark (6 targets from CryoBoltz), and a sparse residue-pair distance constraint task (24 multi-domain systems). Baselines include the unguided Protenix Prior, DPS within Protenix, and the published CryoBoltz baseline (built on Boltz-1).

| Benchmark / Dataset | Metric | Prior (Protenix) | DPS (Protenix) | EmbedOpt (Ours) | CryoBoltz (Boltz-1) |
|---|---|---|---|---|---|
| Synthetic Cryo-EM (77 systems, median) | Map correlation CC mask ↑ | 0.64 | 0.80 | **0.89** | -- |
| Synthetic Cryo-EM (77 systems, median) | MolProbity score ↓ | 0.70 | 0.71 | **0.77** | -- |
| Real Cryo-EM (6 targets, median) | Map correlation CC mask ↑ | 0.58 | 0.74 | **0.81** | 0.76 |
| Real Cryo-EM (6 targets, median) | MolProbity score ↓ | 0.82 | 0.85 | **0.84** | 1.95 |
| Distance Constraints (24 systems, 50 steps) | Constraints passed (% passed) ↑ | 25.0% | 15.0% | **75.0%** | -- |

### Ablation Study
On the synthetic cryo-EM benchmark, an ablation across learning rate (LR) regimes and energy relaxation states reveals the critical role of embedding optimization in preventing manifold collapse (values reported as median [IQR]):

| Configuration / LR Regime | Unrelaxed CC mask ↑ | Relaxed CC mask ↑ | Unrelaxed MolProbity ↓ | Relaxed MolProbity ↓ | Note |
|---|---|---|---|---|---|
| Prior (Unguided) | 0.68 [0.47, 0.82] | 0.64 [0.44, 0.79] | 1.54 [1.42, 1.69] | 0.70 [0.60, 0.83] | Baseline fails to match targets off dominant mode |
| DPS (Moderate LR: 0.01~0.5) | 0.84 [0.69, 0.92] | 0.80 [0.66, 0.89] | 1.52 [1.37, 1.76] | 0.71 [0.59, 0.88] | Narrow operating window; degrades at high guidance |
| DPS (High LR: $\ge 0.5$) | 0.30 [0.00, 0.49] | 0.01 [-0.01, 0.05] | 4.48 [4.34, 4.66] | 3.27 [2.72, 3.97] | Severe manifold departure; 61.3% degenerate unparsed |
| EmbedOpt (Moderate LR: 0.01~0.5) | 0.95 [0.86, 0.98] | 0.89 [0.79, 0.94] | 1.92 [1.60, 2.43] | 0.77 [0.64, 0.90] | Consistently superior map fit with robust geometry |
| EmbedOpt (High LR: $\ge 0.5$) | 0.98 [0.93, 0.99] | 0.89 [0.73, 0.94] | 3.60 [2.77, 4.35] | 1.37 [0.89, 2.26] | Only 0.2% degenerate; fully repaired by relaxation |

### Key Findings
- **Robustness across two orders of magnitude**: EmbedOpt exhibits a stable performance plateau across learning rates from $\alpha = 0.01$ to $1.0$, whereas DPS degrades sharply beyond $\alpha \approx 0.1$.
- **4x step reduction via smooth optimization**: When reducing reverse diffusion steps from 200 to 50 on distance-constrained targets, DPS collapses (passing $<15\%$ of constraints), whereas EmbedOpt maintains $>75\%$ median satisfaction and MolProbity $<2.0$.
- **Resolving large conformational rearrangements**: On challenging targets with prior mismatch (such as 8H1I, initial $CC = 0.42$), DPS gets trapped in local minima ($CC = 0.58$), while EmbedOpt successfully reorients domains to achieve $CC = 0.93$.
- **Superior stereochemistry on real experimental data**: On 5 out of 6 experimental cryo-EM targets, EmbedOpt outperforms CryoBoltz across CC mask, MolProbity, and RMSD, avoiding the severe reward-fitting artifacts that plague coordinate-guided baselines.

## Highlights & Insights
- **Establishing embedding space as an orthogonal steering axis**: Prior inverse problem solvers focused almost exclusively on coordinate-space perturbations. Demonstrating that optimizing coevolutionary embeddings dynamically reshapes priors opens a powerful new paradigm for biomolecular modeling.
- **Self-regularizing manifold geometry**: Because the denoiser network maps embeddings through learned structural priors, embedding updates are inherently constrained to biologically plausible structural manifolds, preventing atomic unraveling.
- **Seamless cross-domain extensibility**: The framework is readily applicable to other biophysical modalities—such as small-angle X-ray scattering (SAXS), NMR chemical shifts, and cross-linking mass spectrometry—without modifying model architectures.

## Limitations & Future Work
- **Reliance on prior manifold coverage**: If the target conformation is completely absent from the pretrained model's learned support (e.g., when MSA information is completely missing or under extreme out-of-distribution mutations), embedding gradient ascent cannot recover the correct structure.
- **Deterministic local optima**: On rare targets (e.g., 8F2R), DPS's stochastic coordinate perturbations escape local traps that EmbedOpt's deterministic ascent enters. Combining global embedding steering with local coordinate exploration represents an attractive hybrid direction.
- **Computational overhead**: Computing pair embedding gradients introduces an $\mathcal{O}(N_{\text{res}}^2)$ memory footprint and requires an additional forward pass, resulting in approximately $1.6\times$ to $1.8\times$ the per-step compute of DPS.

## Related Work & Insights
- **vs DPS (Diffusion Posterior Sampling)**: DPS perturbs noisy coordinates directly and suffers from severe instability under large prior-likelihood mismatch; EmbedOpt optimizes the conditioning embeddings to adapt the prior itself, providing trust-region stability.
- **vs CryoBoltz**: CryoBoltz relies on complex multi-scale heuristic schedules across diffusion stages and exhibits severe geometric distortions; EmbedOpt achieves higher fidelity using a uniform objective throughout sampling.
- **vs MSA Subsampling (AFsample)**: Subsampling MSAs explores alternative conformations via stochastic input perturbations without guidance; EmbedOpt directly guides the search using experimental likelihood rewards.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering the optimization of conditional embeddings as an orthogonal steering axis for protein diffusion models, supported by rigorous trust-region analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking across distance constraints, 77 synthetic systems, and 6 real experimental cryo-EM targets with extensive ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant mathematical derivations, and candid analysis of algorithmic regimes and failure modes.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, hyperparameter-robust tool for biophysical structure determination that significantly lowers the barrier for experimental integration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Spectral Feedback for Test-Time Alignment of Protein Diffusion Models](https://en.papernotes.org/NeurIPS2026/computational_biology/spectral_feedback_for_test-time_alignment_of_protein_diffusion_models/)
- [\[ICLR 2026\] DriftLite: Lightweight Drift Control for Inference-Time Scaling of Diffusion Models](../../ICLR2026/computational_biology/driftlite_lightweight_drift_control_for_inference-time_scaling_of_diffusion_mode.md)
- [\[NeurIPS 2025\] Remasking Discrete Diffusion Models with Inference-Time Scaling](../../NeurIPS2025/computational_biology/remasking_discrete_diffusion_models_with_inference-time_scaling.md)
- [\[NeurIPS 2025\] Steering Generative Models with Experimental Data for Protein Fitness Optimization](../../NeurIPS2025/computational_biology/steering_generative_models_with_experimental_data_for_protein_fitness_optimizati.md)
- [\[ICML 2025\] Steering Protein Language Models](../../ICML2025/computational_biology/steering_protein_language_models.md)

</div>

<!-- RELATED:END -->
