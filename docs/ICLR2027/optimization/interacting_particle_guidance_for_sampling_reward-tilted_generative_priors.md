---
title: >-
  [Paper Note] Interacting Particle Guidance for Sampling Reward-tilted Generative Priors
description: >-
  [ICLR 2027][Optimization & Theory][Interacting Particle Guidance] Proposes a training-free, closed-form RKHS interacting drift that cancels the Feynman-Kac reweighting term, eliminating SMC particle collapse with negligible overhead across GMMs, image inpainting, and protein structure inference.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Interacting Particle Guidance
  - Reward-tilted Generative Prior
  - Diffusion and Flow Models
date: 2026-12-18
content_hash: 8e9d2798ec8b1924
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/) for clean math rendering, diagrams, and cross-venue search.

# Interacting Particle Guidance for Sampling Reward-tilted Generative Priors

**Conference**: ICLR 2027  
**arXiv**: [2609.37227](https://arxiv.org/abs/2609.37227)  
**OpenReview**: [https://openreview.net/forum?id=uVnBtqEgSk](https://openreview.net/forum?id=uVnBtqEgSk)  
**Area**: Optimization & Theory  
**Keywords**: Interacting Particle Guidance, Reward-tilted Generative Prior, Diffusion and Flow Models, Feynman-Kac PDE, Reproducing Kernel Hilbert Space  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/](https://en.papernotes.org/ICLR2027/optimization/interacting_particle_guidance_for_sampling_reward-tilted_generative_priors/)  

## TL;DR
This paper introduces Interacting Particle Guidance (IPG), a training-free inference-time steering method that solves for an interacting corrective drift in a reproducing kernel Hilbert space (RKHS) in closed form to cancel the Feynman-Kac PDE reweighting term, replacing SMC resampling with unweighted particle transport to eliminate particle collapse at negligible runtime overhead.

## Background & Motivation
Dynamic measure transport models—specifically diffusion and flow-based models—excel at unconditional synthesis, yet practical applications frequently require steering a pretrained prior toward specific attributes or observed measurements without retraining. Formally, this inference-time steering problem amounts to sampling from an exponentially reward-tilted generative prior, $p_1(x) \propto q_1(x)\exp(R(x))$. Heuristic guidance methods such as DPS inject reward gradients directly into the sampling dynamics, which is computationally convenient but introduces uncontrolled approximation bias with no guarantee of targeting $p_1$.

Sequential Monte Carlo (SMC) frameworks such as Feynman-Kac correctors (FKC) address this bias by propagating weighted particles along an interpolating density path and periodically resampling to approximate the target distribution. However, when the prior is a large neural generative model, GPU memory severely restricts the particle budget (often $N=16$). In high dimensions with so few particles, importance weights rapidly degenerate and resampling triggers severe particle collapse, effectively reducing SMC to local best-of-$N$ search. Learning a neural transport field to suppress weight variance (as in NETS) sacrifices the training-free appeal of test-time steering, while linear drifts over predefined bases (as in DriftLite) fail to drive reweighting to zero, still require resampling, and rely on expensive Hutchinson trace estimators to approximate divergences.

To break this trade-off, the authors examine the continuous-time Feynman-Kac PDE governing reward-tilted marginals and replace importance reweighting with inter-particle transport. **Core idea: estimate an interacting corrective drift in an RKHS by minimizing the Stein-operator residual of the Feynman-Kac PDE in closed form, canceling the reweighting term so that an unweighted particle system tracks the reward-tilted generative prior with negligible computational overhead.**

## Method

### Overall Architecture
Given a pretrained diffusion or flow model providing the vector field $v_t(x)$ and prior score $\nabla \log q_t(x)$, together with a reward schedule $r(x,t)$ satisfying $r(x,0)=0$ and $r(x,1)=R(x)$, IPG evolves $N$ unweighted particles jointly from $t=0$ to $t=1$. At each discrete time step, the algorithm evaluates the tilted score and the reward rate along the prior flow, solves an $N \times N$ linear system built from a Stein kernel Gram matrix to obtain the interacting corrective drift $u_t$ (with an optional Stein control variate projection in IPG-CV), and updates all particles by combining the prior drift, Langevin guidance, and corrective drift without any reweighting or resampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initialize N unweighted particles<br/>Sample from base distribution"] --> B["Evaluate tilted score and reward rate<br/>Prior flow + reward gradient"]
    B --> C["Corrective Drift Canceling Reweighting<br/>Form Stein-operator PDE residual"]
    C -->|Standard IPG| D["Closed-Form RKHS Interacting Drift<br/>Solve N×N Stein kernel linear system"]
    C -->|IPG-CV variant| E["Stein Control Variate Variant<br/>Centered projection for expectation"]
    D --> F["Unweighted particle SDE update<br/>Prior flow + Langevin + corrective drift"]
    E --> F
    F -->|Next time step| B
    F -->|t = 1| G["Output N diverse target samples"]
```

### Key Designs

**1. Corrective Drift Canceling Reweighting: Turning Importance Weights into Spatial Transport**

Along the reward-tilted path $p_t(x) \propto q_t(x)\exp(r(x,t))$, the intermediate densities satisfy a Feynman-Kac PDE whose source term $g_t(x) = \partial_t r(x,t) + \langle v_t(x), \nabla r(x,t) \rangle$ drives log-weight accumulation. Even when $p_t$-invariant Langevin drift and diffusion terms are added as in FKC, the weight evolution remains untouched, leaving the particle system vulnerable to high-dimensional weight degeneracy.

IPG introduces an auxiliary corrective drift $u_t(x)$ by adding and subtracting $\nabla \cdot (u_t p_t) = p_t S_{p_t} u_t$ in the PDE, where $S_{p_t} u_t = \nabla \cdot u_t + \langle u_t, \nabla \log p_t \rangle$ is the Stein operator. This shifts $u_t$ into the particle transport velocity $v_t + u_t$ while modifying the reweighting term to $S_{p_t} u_t + g_t - \mathbb{E}_{p_t}[g_t]$. Whenever $u_t$ satisfies the residual equation below, the log-weights remain constant across all particles:

$$S_{p_t} u_t(x) + g_t(x) - \mathbb{E}_{p_t}[g_t] = 0$$

Consequently, distribution correction happens through continuous inter-particle transport rather than discrete culling and duplication. The authors also show in Appendix C that second-order diffusion-reweighting can be rewritten as a special case of first-order drift-reweighting, confirming that optimizing a corrective drift $u_t$ already captures the available degrees of freedom.

**2. Closed-Form RKHS Interacting Drift: Training-Free and Divergence-Free Approximation**

Solving the residual PDE exactly in high dimensions is intractable, so IPG restricts $u_t$ to the $d$-fold Cartesian product $\mathcal{H}_k^d$ of an RKHS associated with kernel $k$ and minimizes the Tikhonov-regularized empirical squared residual at each time step, following Stein transport. Approximating expectations with the $N$ particles yields a unique closed-form minimizer:

$$u_t(x) = \frac{1}{N} \sum_{j=1}^{N} \phi_j \left[ k(x, X_t^j) \nabla \log p_t(X_t^j) + \nabla_{X_t^j} k(x, X_t^j) \right], \quad \left(\frac{1}{N}\xi + \lambda I_N\right)\phi = -\mathrm{g}_t$$

Here $\xi \in \mathbb{R}^{N \times N}$ is the Stein kernel Gram matrix assembled solely from pairwise kernel evaluations, kernel gradients, and inner products of the tilted scores already computed for Langevin guidance, while $\mathrm{g}_t$ is the centered source vector. This formulation avoids differentiating through the pretrained neural vector field $v_t$ or score network—completely eliminating the slow, high-variance Hutchinson trace estimates required by DriftLite. Moreover, because generative priors operate with moderate particle counts ($N=16$ to $256$), solving the $N \times N$ linear system adds virtually zero overhead. Under this solution, the residual log-weight update simplifies to $\mathrm{d}\omega_t^i = -\lambda \phi_i \mathrm{d}t$, which becomes negligible for small $\lambda$ and permits dropping particle weights altogether.

**3. Stein Control Variate Variant: Jointly Estimating the Log-Partition Derivative**

Standard IPG replaces $\mathbb{E}_{p_t}[g_t]$ (the time derivative of the log normalizing constant $\partial_t \log Z_t$) with the raw empirical mean of $g_t$, which can be noisy when $N$ is small. Inspired by Stein control variates, IPG-CV treats $\mu_t = \mathbb{E}_{p_t}[g_t]$ as a free scalar parameter jointly minimized with $u_t$ in the regularized residual objective.

Substituting the optimal $\mu_t = \frac{1}{N}\sum_{i=1}^{N}(S_{p_t} u_t(X_t^i) + g_t(X_t^i))$ modifies the closed-form solution simply by sandwiching the Gram matrix and projecting $\phi$ with the centering matrix $\Pi = I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$:

$$u_t(x) = \frac{1}{N}\sum_{j=1}^{N}(\Pi\phi)_j \left[ k(x, X_t^j)\nabla\log p_t(X_t^j) + \nabla_{X_t^j} k(x, X_t^j) \right], \quad \left(\frac{1}{N}\Pi\xi\Pi + \lambda I_N\right)\phi = -\mathrm{g}_t$$

At any fixed time $t$, this objective matches the unregularized NETS training loss without requiring neural network optimization, while preserving closed-form execution and improving posterior quality under tight particle budgets such as $N=16$ protein structure inference.

### Loss & Training
Both IPG and IPG-CV are completely training-free inference algorithms that minimize the local Tikhonov-regularized empirical residual $\hat{\mathcal{L}}(u_t) = \|P S_{p_t,N} u_t + \mathrm{g}_t\|_{w_t}^2 + \lambda \|u_t\|_{\mathcal{H}_k^d}^2$ at each step ($P=I_N$ for IPG and $P=\Pi$ for IPG-CV). Across all experiments, the authors use an RBF kernel with an adaptive median-heuristic bandwidth $\sigma_k^2 = \text{median}^2 / \log N$ recomputed at every step. On the 256-dimensional GMM benchmark, sampling uses $K=500$ uniform steps, $N=256$ particles, constant Langevin scale $\sigma_t = 3$, and $\lambda = 10^{-3}$. On high-dimensional generative priors, both image inpainting ($K=200$, AFHQ Cat) and protein backbone inference ($K=500$, Proteina) use $N=16$ particles due to GPU memory, a decaying Langevin noise schedule $\sigma_t = 1 - t$ to counter score blow-up near $t=1$, and regularization $\lambda = 10^{-1}$ (inpainting) or $\lambda = 10^{-2}$ (proteins), where weighted diagnostics confirm $\text{ESS}/N \ge 0.999$.

## Key Experimental Results

### Main Results
On a 256-dimensional 10-component Gaussian mixture prior with a 128-dimensional linear-Gaussian observation and exact closed-form posterior ($N=256$, averaged over 5 random instances), IPG and IPG-CV outperform both FKC and DriftLite by wide margins without any resampling:

| Method | Resampling | ESS/N ↑ | Mean Error ↓ | MMD ↓ | SWD ↓ |
|--------|------------|---------|--------------|-------|-------|
| FKC | None | 0.006 ± 0.002 | 7.593 ± 1.337 | 0.876 ± 0.165 | 0.682 ± 0.112 |
| FKC | Adaptive | 0.771 ± 0.203 | 4.485 ± 0.872 | 0.184 ± 0.042 | 0.311 ± 0.055 |
| FKC | Every step | 1.000 ± 0.000 | 3.685 ± 0.741 | 0.148 ± 0.021 | 0.260 ± 0.043 |
| DriftLite | None | 0.011 ± 0.004 | 5.691 ± 1.194 | 0.619 ± 0.139 | 0.509 ± 0.092 |
| DriftLite | Adaptive | 0.864 ± 0.169 | 2.178 ± 0.357 | 0.097 ± 0.007 | 0.168 ± 0.021 |
| DriftLite | Every step | 1.000 ± 0.000 | 2.483 ± 0.243 | 0.085 ± 0.004 | 0.182 ± 0.012 |
| IPG | None | – | **0.841 ± 0.051** | **0.012 ± 0.002** | **0.093 ± 0.002** |
| IPG-CV | None | – | 0.842 ± 0.031 | 0.013 ± 0.002 | **0.093 ± 0.002** |

On $256 \times 256$ AFHQ Cat image inpainting using a 1-Rectified Flow prior ($N=16$, 50 test images, Half and Box masks), FKC and DriftLite suffer severe particle collapse, whereas IPG and IPG-CV generate perceptually diverse posterior samples with stronger best-of-$N$ fidelity and virtually the same runtime as FKC (122.9s vs. 122.1s per image, compared to 444.3s for DriftLite):

| Mask | Method | PSNR Avg/Best ↑ | SSIM Avg/Best ↑ | LPIPS Avg/Best ↓ | Cov. trace ↑ | LPIPS div. ↑ | Runtime/img |
|------|--------|-----------------|-----------------|------------------|--------------|--------------|-------------|
| Half | FKC | 15.99 / 15.99 | 0.4534 / 0.4537 | 0.3352 / 0.3341 | 24.61 | 0.0041 | 122.1s |
| Half | DriftLite | 15.51 / 15.52 | 0.4392 / 0.4401 | 0.3466 / 0.3443 | 70.56 | 0.0125 | 444.3s |
| Half | IPG | 15.74 / **17.98** | 0.4427 / **0.4894** | 0.3455 / **0.3058** | **7990.21** | 0.2307 | 122.9s |
| Half | IPG-CV | 15.68 / 17.79 | 0.4418 / 0.4889 | 0.3462 / 0.3060 | 7742.43 | **0.2311** | 122.9s |
| Box | FKC | 24.53 / 24.53 | 0.6737 / 0.6739 | 0.1866 / 0.1859 | 14.02 | 0.0020 | 122.1s |
| Box | DriftLite | 24.45 / 24.45 | 0.6742 / 0.6750 | 0.1884 / 0.1863 | 46.97 | 0.0065 | 444.3s |
| Box | IPG | 24.29 / 25.22 | 0.6624 / 0.6708 | 0.1981 / 0.1830 | 1005.08 | 0.0957 | 122.9s |
| Box | IPG-CV | 24.26 / **25.28** | 0.6622 / 0.6711 | 0.1994 / **0.1819** | **1028.86** | **0.0964** | 122.9s |

On protein backbone structure inference from 3% noisy pairwise $\alpha$-carbon distances using the 60M-parameter Proteina flow prior ($N=16$, 15 PDB targets), the rotation-invariant likelihood implies a uniform posterior over 3D orientations (expected pairwise rotation diversity $126.5^\circ$). IPG-CV matches this theoretical rotational diversity, cuts best-of-$N$ $\text{RMSD}_{\text{gt}}$ from 6.84–8.06 Å down to 1.23 Å, and produces at least one designable structure on all 15 targets:

| Method | $\text{RMSD}_{\text{obs}}$ Avg/Best (Å) ↓ | $\text{RMSD}_{\text{gt}}$ Avg/Best (Å) ↓ | Rot. div. (°) ↑ | RMSD div. (Å) ↑ | Any designable ↑ | Runtime/target |
|--------|-------------------------------------------|------------------------------------------|-----------------|-----------------|------------------|----------------|
| FKC | 1.225 / 1.200 | 8.119 / 8.060 | 0.6 | 0.677 | 7/15 | 125.7s |
| DriftLite | 1.188 / 1.163 | 6.907 / 6.840 | 0.7 | 0.756 | 8/15 | 460.6s |
| IPG | 1.308 / 1.053 | 7.881 / 1.298 | 122.1 | **7.981** | 13/15 | 126.0s |
| IPG-CV | 1.290 / **1.048** | 7.543 / **1.232** | **126.9** | 7.800 | **15/15** | 126.0s |

### Ablation Study
In Appendices D.1 and D.2 on the 256D GMM benchmark, the authors isolate two design questions: (1) replacing overdamped Langevin updates with noise-perturbed SVGD, and (2) replacing the closed-form RKHS drift with neural corrective drifts (2-layer 512-unit MLP or 2-layer Transformer optimized for 50 inner iterations per step with Hutchinson trace estimation and no resampling).

| Config (256D GMM) | Resampling | ESS/N ↑ | Mean Error ↓ | MMD ↓ | SWD ↓ | Note |
|-------------------|------------|---------|--------------|-------|-------|------|
| FKC + Noisy SVGD | Every step | 1.000 ± 0.000 | 0.867 ± 0.070 | 0.184 ± 0.018 | 0.173 ± 0.011 | SVGD repulsion alone still lags far behind IPG |
| DriftLite + Noisy SVGD | Every step | 1.000 ± 0.000 | 1.226 ± 0.117 | 0.124 ± 0.009 | 0.146 ± 0.007 | Lower mean error but MMD remains an order of magnitude worse |
| IPG + Noisy SVGD | None | – | 0.850 ± 0.054 | 0.013 ± 0.003 | 0.093 ± 0.002 | Matches overdamped Langevin + IPG |
| IPG-CV + Noisy SVGD | None | – | 0.850 ± 0.047 | **0.011 ± 0.002** | 0.092 ± 0.002 | Slight MMD gain; confirms corrective drift is the main driver |
| Neural Drift (MLP-CV) | None | 0.983 ± 0.004 | 0.697 ± 0.035 | 0.019 ± 0.004 | 0.089 ± 0.001 | Slightly lower mean error but worse MMD and heavy inner-loop cost |
| Neural Drift (Transformer-CV) | None | 0.985 ± 0.001 | 0.687 ± 0.020 | 0.021 ± 0.003 | **0.089 ± 0.002** | High compute overhead without beating closed-form RKHS on MMD |

### Key Findings
- **Elimination of particle collapse**: Even with per-step systematic resampling, FKC and DriftLite collapse onto near-identical samples in both image inpainting (Half-mask LPIPS diversity 0.0041 and 0.0125 vs. 0.2311 for IPG-CV) and protein structure inference ($0.6^\circ$–$0.7^\circ$ rotational diversity vs. $126.9^\circ$ for IPG-CV).
- **Negligible computational overhead**: Because the Stein Gram matrix reuses already-computed scores and analytic kernel derivatives, IPG and IPG-CV add less than 0.7% runtime over FKC (122.9s vs. 122.1s on images; 126.0s vs. 125.7s on proteins), whereas DriftLite is over 3.6× slower due to central-difference Hutchinson trace estimation.
- **Interacting repulsion alone cannot replace the corrective drift**: Swapping Langevin dynamics for noisy SVGD improves FKC and DriftLite on mean error, yet their MMD remains roughly an order of magnitude worse than IPG (0.184 / 0.124 vs. 0.011–0.013), confirming that explicitly canceling the Feynman-Kac source term is essential.
- **IPG-CV shines under tight particle budgets**: While IPG and IPG-CV perform similarly on GMMs and image inpainting, incorporating the Stein control variate on the 16-particle protein benchmark improves designability coverage from 13/15 to 15/15 and aligns rotational diversity closely with the $126.5^\circ$ theoretical expectation.

## Highlights & Insights
- **Closed-form RKHS transport in place of SMC resampling**: Embedding Stein transport directly into the reward-tilted Feynman-Kac PDE converts an intractable PDE control problem into a tiny $N \times N$ linear solve, delivering training-free, unweighted posterior sampling without collapse.
- **Bypassing neural divergence estimation**: Rather than estimating $\nabla \cdot v_t$ or $\Delta \log q_t$ through expensive Hutchinson trace approximations like DriftLite, IPG shifts all divergence operators onto an analytically differentiable kernel $k(\cdot,\cdot)$, a clean trick readily transferable to other diffusion/flow inverse-problem solvers.
- **Smooth interpolation between transport and SMC**: The regularization weight $\lambda$ governs the exact residual log-weight update $-\lambda \phi_i \mathrm{d}t$, providing a principled knob to trade off pure unweighted transport (small $\lambda$) against variance-reduced weighted SMC (larger $\lambda$) when needed.

## Limitations & Future Work
- **Crossing steep energy barriers**: As the authors note, replacing resampling with local transport can struggle to move particles across high energy barriers in strongly multimodal posteriors when intermediate reward gradients $\|\nabla r(x,t)\|$ are weak relative to the prior score $\|\nabla \log q_t(x)\|$; tuning the interpolating path $p_t$ or increasing $\lambda$ to reintroduce occasional resampling are promising remedies.
- **Data-agnostic RBF kernel**: All experiments rely on a simple median-heuristic RBF kernel in raw pixel or coordinate space, which may be suboptimal for complex high-dimensional manifolds; employing learned deep kernels or computing interactions in a pretrained latent space could further boost fidelity.
- **Scaling to large particle counts and prior quality**: Solving the $N \times N$ linear system scales as $O(N^3)$, which is negligible for $N \le 256$ but would require iterative or low-rank solvers for thousands of particles; performance also inherits limitations of the unmodified prior (e.g., Proteina's <20% baseline designability causes high average $\text{RMSD}_{\text{gt}}$ despite strong best-of-$N$ accuracy).

## Related Work & Insights
- **vs FKC (Skreta et al., 2025)**: Both methods start from the exact same reward-tilted Feynman-Kac PDE, but FKC relies solely on Langevin dynamics plus SMC reweighting and resampling, leading to severe particle collapse under small $N$; IPG cancels the reweighting term via a closed-form RKHS drift at virtually identical runtime.
- **vs DriftLite (Ren et al., 2026)**: DriftLite restricts the corrective drift to a 3-basis linear span ($v_t$, $\nabla \log q_t$, $\nabla r$), which leaves substantial residual weights requiring resampling and demands costly Hutchinson trace estimates (3.6× slower); IPG achieves far higher expressiveness in an RKHS without trace estimation or resampling.
- **vs NETS (Albergo & Vanden-Eijnden, 2025) & Stein Transport (Nüsken, 2024)**: NETS trains neural networks over simulated trajectories to learn the corrective drift and log-partition function, breaking training-free inference; Stein transport moves particles deterministically from a tractable prior ($v_t=0, \sigma_t=0$). IPG bridges the two by letting a closed-form RKHS drift cancel only the residual reward-tilting weights of a pretrained generative flow.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly marries Stein transport with the reward-tilted Feynman-Kac PDE to yield a training-free, trace-free RKHS corrective drift that eliminates SMC particle collapse.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers exact-posterior 256D GMMs, high-res image inpainting, protein backbone inference, and SVGD/neural-drift ablations with runtime and diversity metrics; adding non-Gaussian reward tasks (e.g., text-to-image alignment) would further strengthen generality.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, rigorous derivations and crisp positioning relative to FKC, DriftLite, NETS, and Stein transport.
- Value: ⭐⭐⭐⭐⭐ Drop-in, nearly zero-overhead improvement over SMC for test-time steering and Bayesian inverse problems with diffusion and flow priors.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)
- [\[ICLR 2027\] Multi-Objective Generative Optimization via Expected Hypervolume Fine-Tuning](multi-objective_generative_optimization_via_expected_hypervolume_fine-tuning.md)
- [\[ICML 2025\] Tilted Sharpness-Aware Minimization](../../ICML2025/optimization/tilted_sharpness-aware_minimization.md)
- [\[ICLR 2026\] Generative Bayesian Optimization: Generative Models as Acquisition Functions](../../ICLR2026/optimization/generative_bayesian_optimization_generative_models_as_acquisition_functions.md)
- [\[ICML 2025\] Generalization and Robustness of the Tilted Empirical Risk](../../ICML2025/optimization/generalization_and_robustness_of_the_tilted_empirical_risk.md)

</div>

<!-- RELATED:END -->
