---
title: >-
  [Paper Note] Test-time scaling of diffusions with flow maps
description: >-
  [NeurIPS 2026][vlm_reasoning][Flow Map] Proposes Flow Map Trajectory Tilting (FMTT) to enable test-time scaling and exact tilted sampling for diffusions via flow-map look-ahead and simplified Jarzynski importance weights.
tags:
  - NeurIPS 2026
  - vlm_reasoning
  - Flow Map
  - Test-time Scaling
  - Diffusion Models
date: 2026-10-26
content_hash: 73db46a47157b100
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/test-time_scaling_of_diffusions_with_flow_maps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/test-time_scaling_of_diffusions_with_flow_maps/) for clean math rendering, diagrams, and cross-venue search.

# Test-time scaling of diffusions with flow maps

**Conference**: NeurIPS 2026  
**arXiv**: [2511.22688](https://arxiv.org/abs/2511.22688)  
**Code**: [https://flow-map-trajectory-tilting.github.io/](https://flow-map-trajectory-tilting.github.io/)  
**Area**: VLM Reasoning  
**Keywords**: diffusion models, flow maps, test-time scaling, reward guidance, vision-language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/test-time_scaling_of_diffusions_with_flow_maps/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/test-time_scaling_of_diffusions_with_flow_maps/)  

## TL;DR
This paper introduces Flow Map Trajectory Tilting (FMTT), an inference-time adaptation framework that leverages flow maps for accurate look-ahead terminal reward evaluation and gradients, collapsing Jarzynski importance weights into an elegant formula and significantly outperforming standard diffusion test-time guidance across geometric and vision-language model rewards.

## Background & Motivation
Continuous-time generative models based on diffusion probabilistic formulations and flow matching transport an initial Gaussian distribution to complex data distributions by integrating neural ordinary or stochastic differential equations (ODEs/SDEs). In downstream applications, users frequently seek to steer generation toward custom objective functions—such as rendering clocks displaying a precise time, enforcing exact geometric symmetries, or adhering to complex visual reasoning constraints posed in natural language. While guidance-based inference adaptation avoids expensive retraining, typical user-specified reward functions (e.g., pretrained classifiers, aesthetic predictors, or vision-language models) are well-defined solely on clean data manifolds at the terminal point $t=1$, leaving intermediate noisy trajectories devoid of meaningful evaluation signals.

This limitation presents a fundamental technical dilemma: computing an exact terminal prediction at every intermediate generation step requires solving a nested differential equation forward to $t=1$, compounding computational expense into a prohibitive quadratic scaling. Conversely, relying on standard one-step denoisers $\mathsf{D}_t(x)$ yields heavily blurred, off-manifold predictions during early high-noise stages ($t \approx 0$). The resulting reward gradients are noisy and misaligned, failing to guide the trajectory effectively. Furthermore, naively incorporating reward gradients into diffusion drift induces trajectory lag, causing the generated distribution to deviate from the true reward-tilted target density.

This paper tackles the challenge from the vantage point of flow maps, which directly parameterize the solution operator of the probability flow ODE. **The core idea is to exploit the tangent and Eulerian identities linking flow maps and instantaneous velocity fields, introducing Flow Map Trajectory Tilting (FMTT) to provide accurate look-ahead reward gradients along the entire trajectory while reducing Jarzynski importance weights to a remarkably simple instantaneous accumulation of terminal rewards, thereby enabling principled test-time search and exact tilted sampling.**

## Method

### Overall Architecture
FMTT enables pretrained flow-based models to sample from a reward-tilted target distribution $\hat{\rho}_1(x) \propto \rho_1(x) e^{r(x)}$ without parameter fine-tuning, or to perform greedy test-time search for reward maximizers. The architecture comprises two synergistic components: (1) an any-step flow map look-ahead operator $X_{s,t}$ that defines a time-dependent reward $r_t(x) = t \cdot r(X_{t,1}(x))$, delivering clean terminal representations and stable reward gradients at arbitrary timesteps; and (2) a particle propagation and reweighting engine governed by Sequential Monte Carlo (SMC) or top-$n$ beam search, which dynamically steers particles along tilted trajectories and balances population weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian Noise Particles X_0 ~ N(0, I)"] --> B["Look-ahead Prediction & Reward Evaluation<br/>Terminal state via X_t,1 + compute ∇r_t"]
    B --> C["Dynamical Drift & Diffusion Step<br/>Velocity field + reward gradient + stochastic noise"]
    C --> D["Importance Log-Weight Evolution<br/>Analytic simplification dA_t/dt = r(X_t,1)"]
    D -->|Sampling Mode| E["SMC Particle Resampling<br/>Softmax probability-weighted cloning & culling"]
    D -->|Searching Mode| F["Top-n Greedy Particle Selection<br/>Retain highest-reward particles & re-clone"]
    E --> G["Iterate to Terminal Output at t=1"]
    F --> G
```

### Key Designs

**1. Accurate Flow Map Look-Ahead and Reward Gradient Formulation**

Standard diffusion guidance techniques rely on the empirical denoiser $\mathsf{D}_t(x) = \mathbb{E}[x_1 | I_t = x]$, which at early generation steps produces a conditional mean that smears across modes, yielding near-zero cosine similarity for backpropagated reward gradients. In contrast, the continuous two-time flow map $X_{s,t}(x)$ directly implements the integral flow operator $X_{s,t}(x_s) = x_t$ and satisfies the Eulerian continuity identity $\partial_s X_{s,t}(x) + b_s(x) \cdot \nabla X_{s,t}(x) = 0$. By setting $r_t(x) = t \cdot r(X_{t,1}(x))$ and utilizing the tangent relation $\lim_{s \to t} \partial_t X_{s,t}(x) = v_{t,t}(x) = b_t(x)$, FMTT queries the terminal state via a single forward evaluation without nested integration, supplying sharp visual predictions and dependable gradients $\nabla_{\tilde{x}_t} r_t(\tilde{x}_t) = t \nabla X_{t,1}(\tilde{x}_t)^\top \nabla r(X_{t,1}(\tilde{x}_t))$ across all $t \in [0, 1]$.

**2. Non-Equilibrium Thermodynamic Weight Simplification and Unbiased Sampling**

Adding the reward gradient $\epsilon_t \nabla r_t$ to an SDE steers particles toward high-reward regions, but their marginal probability density $\tilde{\rho}_t$ fails to match the true tilted density $\hat{\rho}_t \propto \rho_t e^{r_t + \hat{F}_t}$. FMTT restores unbiased sampling by introducing trajectory importance weights $A_t$ inspired by non-equilibrium statistical mechanics and the Jarzynski equality. In the general setting, $A_t$ requires integrating complex spatial divergence terms. However, under the flow map formulation $r_t(x) = t \cdot r(X_{t,1}(x))$ and invoking the Eulerian identity $\partial_t X_{t,1}(x) + \nabla X_{t,1}(x) b_t(x) = 0$, all advection and divergence terms cancel out exactly:
$$\frac{\mathrm{d}A_t}{\mathrm{d}t} = r(X_{t,1}(\tilde{x}_t))$$
This result (Proposition 2.2) establishes that the log-weight accumulation rate is simply the scalar reward evaluated on the predicted terminal image. This property enables exact SMC resampling, minimizes thermodynamic length, and prevents particle weight degeneracy.

**3. Reward-Modified Drift and Test-Time Search Scaling**

To accelerate reward ascent in high-dimensional generative tasks such as text-to-image synthesis, FMTT incorporates reward gradients directly into the velocity field drift, creating a generalized SDE:
$$\mathrm{d}\tilde{x}_t = \left[ v_{t,t}(\tilde{x}_t) + \chi_t \nabla r_t(\tilde{x}_t) + \epsilon_t (s_t(\tilde{x}_t) + \nabla r_t(\tilde{x}_t)) \right] \mathrm{d}t + \sqrt{2\epsilon_t} \mathrm{d}W_t$$
where $\chi_t$ modulates the drift tilt. For exact mathematical sampling, setting $\chi_t = 0$ achieves minimal thermodynamic length and lowest total discrepancy. For high-dimensional search tasks where mode-seeking is preferred, setting $\chi_t = \eta_t = \frac{1.05(1-t)}{t+0.05}$ maximizes reward ascent. Coupled with top-$n$ selection and particle cloning, FMTT transitions from unbiased Monte Carlo sampling into an aggressive test-time search algorithm capable of exploring distribution tails and out-of-distribution (OOD) modes that base diffusion models cannot normally reach.

### A Worked Example
Consider generating an image of an analog clock displaying precisely "4:45":
1. **Particle Initialization**: At $t=0$, sample $N=32$ independent Gaussian noise latents and clone each $C=2$ times into 64 active candidate particles.
2. **Look-Ahead & VLM Feedback**: At timestep $t_k$, the flow map network computes the 1-step look-ahead image $X_{t_k, 1}(x_{ij}^k)$ for each particle. A pretrained VLM evaluates three binary sub-questions ("Is the hour hand between 4 and 5?", "Is the minute hand on 9?", "Is the second hand on 12?"), and their aggregated sigmoid logit score provides a scalar reward. Backpropagating through the flow map yields the guiding gradient $\nabla r_{t_k}$.
3. **Trajectory Tilting**: Each particle updates its latent state via the tilted SDE, bending trajectory paths toward the subspace of 4:45 clock representations.
4. **Intermediate Resampling**: At step $k=100$, the algorithm ranks particles by current look-ahead rewards, retains the top 32 candidates, and re-clones them while discarding failing trajectories. Generation concludes at $t=1$, producing crisp, physically accurate clock hands conforming to the user-specified time.

### Loss & Training
FMTT operates entirely at inference time and requires no parameter fine-tuning. The underlying base generative backbone uses a 4-step distilled flow map model derived from FLUX.1-dev via Align Your Flow. During inference, the continuous process is discretized using an Euler-Maruyama scheme with $K$ integration steps ($K=200$ for MNIST sampling; $K=4$ for text-to-image), particle counts $N \in [8, 256]$, and diffusion coefficient $\epsilon_t = 1-t$. VLM reward signals are provided by Skywork-VL Reward or Qwen2.5-VL using the logit difference $\mathrm{sigmoid}(\mathrm{logits}[\text{Yes}] - \mathrm{logits}[\text{No}])$.

## Key Experimental Results

### Main Results
On the GenEval benchmark (550 object-focused prompts measuring text-to-image alignment across count, color, position, and binding), FMTT demonstrates superior performance over gradient-free search and latent optimization baselines:

| Method | Mean ↑ | Single Obj. ↑ | Two Obj. ↑ | Counting ↑ | Colors ↑ | Position ↑ | Attr. Binding ↑ | NFE |
|---|---|---|---|---|---|---|---|---|
| FLUX.1 [dev] (Base) | 0.65 | 0.99 | 0.78 | 0.70 | 0.78 | 0.18 | 0.45 | 180 |
| Flow Map (4-step) | 0.62 | 0.99 | 0.72 | 0.63 | 0.80 | 0.19 | 0.39 | 16 |
| FLUX.1 [dev] + Best-of-NN | 0.75 | 0.99 | 0.94 | 0.83 | 0.86 | 0.26 | 0.57 | 1440 |
| Flow Map + Best-of-NN | 0.73 | 1.00 | 0.88 | 0.82 | 0.85 | 0.25 | 0.59 | 128 |
| Flow Map + Multi-best-of-NN | 0.76 | 1.00 | 0.95 | 0.84 | 0.85 | 0.26 | 0.69 | 1280 |
| Flow Map + Beam Search | 0.75 | 1.00 | 0.92 | 0.86 | 0.85 | 0.29 | 0.58 | 1200 |
| Flow Map + ReNO | 0.71 | 0.98 | 0.89 | 0.79 | 0.89 | 0.20 | 0.57 | 1280 |
| **FMTT (Ours - Full)** | **0.79** | **1.00** | **0.97** | **0.90** | **0.91** | **0.30** | **0.64** | 1400 |
| FMTT (1-step denoiser look-ahead) | 0.75 | 0.99 | 0.90 | 0.87 | 0.87 | 0.26 | 0.59 | 350 |
| FMTT (4-step diffusion look-ahead) | 0.75 | 0.99 | 0.93 | 0.86 | 0.89 | 0.27 | 0.57 | 1400 |

### Ablation Study
On the UniGenBench++ comprehensive semantic evaluation benchmark (600 prompts evaluated by Qwen2.5-VL-72B across detailed image attributes), we compare scaling behaviors across compute budgets and look-ahead mechanisms:

| Config | Particles $N$ | Mean Score | Entity Layout | Logical Reasoning | Text Generation | NFE |
|---|---|---|---|---|---|---|
| FLUX.1 [dev] (Base) | - | 61.78 ± 3.58 | 67.16 ± 4.32 | 24.08 ± 3.63 | 30.17 ± 5.77 | 180 |
| Best-of-NN | N=16 | 67.57 ± 1.53 | 72.95 ± 2.26 | 31.19 ± 2.34 | 36.49 ± 4.01 | 720 |
| Best-of-NN | N=64 | 70.93 ± 1.38 | 77.99 ± 1.71 | 38.30 ± 4.12 | 42.82 ± 3.29 | 2880 |
| Best-of-NN | N=256 | 73.75 ± 1.06 | 80.97 ± 1.54 | 45.18 ± 3.14 | 44.83 ± 3.54 | 11520 |
| FMTT (1-step denoiser) | N=64 | 70.89 ± 1.32 | 78.36 ± 3.03 | 37.61 ± 4.05 | 43.97 ± 2.21 | 2880 |
| FMTT (1-step denoiser) | N=256 | 72.90 ± 0.89 | 81.53 ± 1.70 | 42.89 ± 4.12 | 39.94 ± 1.88 | 11520 |
| **FMTT (1-step flow map)** | N=64 | 71.13 ± 0.62 | 77.05 ± 2.66 | 37.39 ± 3.39 | 45.11 ± 3.39 | 960 |
| **FMTT (1-step flow map)** | N=256 | 74.86 ± 0.50 | 81.72 ± 2.14 | 46.33 ± 1.38 | 46.55 ± 4.10 | 3840 |
| **FMTT (2-step flow map)** | N=256 | 75.55 ± 0.53 | 81.53 ± 1.10 | 46.79 ± 1.45 | 47.70 ± 3.09 | 6720 |
| **FMTT (4-step flow map)** | N=256 | **75.14 ± 0.80** | 80.41 ± 1.10 | 45.87 ± 2.25 | **50.86 ± 2.62** | 12480 |

### Key Findings
- **Denoiser Look-Ahead Breakdown**: In UniGenBench++ test-time scaling, the 1-step denoiser variant fails to outperform standard gradient-free Best-of-NN. The primary cause is severe image smearing at high-noise stages, producing noisy gradients that waste compute without improving semantic alignment.
- **Superior Scaling Efficiency of Flow Maps**: FMTT with a 1-step flow map achieves a score of 74.86% using only 3840 NFE ($N=256$), surpassing Best-of-NN's 73.75% achieved at 11520 NFE. Flow map look-ahead provides better quality at less than one-third the computational cost.
- **Validation of Thermodynamic Length**: In controlled MNIST sampling experiments ($\chi_t = 0$), FMTT records the lowest total discrepancy and thermodynamic length, with both average reward and class entropy matching theoretical ground truth values within error bars.

## Highlights & Insights
- **Dual Perspective of Flow Map & Euler Identity**: Bridging differential velocity fields and integral flow maps enables leveraging the identity $\partial_t X_{t,1} + \nabla X_{t,1} b_t = 0$, reducing non-equilibrium importance weight differentials into a straightforward accumulation of clean-image rewards.
- **Pioneering Use of Pretrained VLMs as Test-Time Rewards**: Demonstrates that multimodal LLM verifiers (e.g., Skywork-VL, Qwen2.5-VL) can provide direct gradient signals during continuous generation, establishing natural language question-answering as an effective reward interface.
- **Exploring Out-of-Distribution Modes**: On tasks requiring strict geometric properties (symmetry, rotation invariance, masked concentration), FMTT's continuous trajectory guidance steers samples away from the base model's bias modes into low-probability tail distributions that rejection sampling cannot discover.

## Limitations & Future Work
- **Susceptibility to VLM Reward Hacking**: When optimized directly against black-box VLM logits, search procedures can exploit model flaws (e.g., painting literal numbers "4:45" onto a clock face rather than positioning the hands). Mitigating this requires hand-crafting decomposed composite queries.
- **Backpropagation Memory Overhead**: Differentiating through large vision-language models or multi-step flow maps incurs noticeable GPU memory and compute overhead compared to inference-only particle filtering.
- **Future Directions**: Investigating zeroth-order or gradient-free flow map steering, and extending FMTT to complex scientific domains such as 3D macromolecular conformation generation and trajectory planning for embodied robotics.

## Related Work & Insights
- **vs ReNO (Eyring et al., 2024)**: ReNO performs gradient ascent solely in the initial latent noise space, constraining generated samples to the base model's learned manifold; FMTT injects guidance dynamically along the continuous SDE trajectory, enabling exploration of out-of-distribution modes.
- **vs Multi-Best-of-NN (Lee et al., 2025)**: Multi-Best-of-NN relies entirely on sampling and rejection filtering without directional steering, resulting in low sample efficiency under sparse or long-tail constraints; FMTT integrates goal-directed gradient guidance with particle search to scale test-time compute efficiently.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical synthesis connecting flow map operators, Eulerian dynamics, and Jarzynski non-equilibrium importance weighting.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning theoretical toy benchmarks (MNIST), human preference metrics (GenEval), fine-grained semantic benchmarks (UniGenBench++), and geometric constraint tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical proofs paired with lucid physical and intuitive interpretations.
- Value: ⭐⭐⭐⭐⭐ Delivers an impactful, principled framework for test-time scaling in continuous generative models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AVIS: Adaptive Test-Time Scaling for Vision–Language Models](avis_adaptive_test-time_scaling_for_visionlanguage_models.md)
- [\[NeurIPS 2026\] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning](when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[CVPR 2026\] UniT: Unified Multimodal Chain-of-Thought Test-time Scaling](../../CVPR2026/vlm_reasoning/unit_unified_multimodal_chain-of-thought_test-time_scaling.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models/)

</div>

<!-- RELATED:END -->
