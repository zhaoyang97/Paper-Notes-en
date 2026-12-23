---
title: "FLASH: Efficient Visuomotor Policy via Sparse Sampling"
date: 2026-10-30
content_hash: 1f93368f30b8959e
description: "FLASH tackles the high inference latency and non-smooth discrete chunking of generative visuomotor policies by parameterizing continuous action trajectories into orthogonal Legendre polynomial coefficients, combining long-stride temporal sparse sampling with history-anchored single-step Flow Matching, and analytically providing velocity feed-forward signals for precise real-time torque control."
tags:
  - Robotics & Embodied AI
  - Visuomotor Policy
  - Flow Matching
  - Legendre Polynomials
  - Sparse Sampling
  - Robot Control
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/flash_efficient_visuomotor_policy_via_sparse_sampling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/flash_efficient_visuomotor_policy_via_sparse_sampling/) for clean math rendering, diagrams, and cross-venue search.

# FLASH: Efficient Visuomotor Policy via Sparse Sampling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15492](https://arxiv.org/abs/2605.15492)  
**Paper**: [https://arxiv.org/abs/2605.15492](https://arxiv.org/abs/2605.15492)  
**Project Page**: [https://b1ue-jay.github.io/FLASH](https://b1ue-jay.github.io/FLASH)  
**Area**: Robotics  
**Keywords**: visuomotor policy, Legendre polynomials, sparse sampling, history-anchored flow matching, torque feedforward control  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/flash_efficient_visuomotor_policy_via_sparse_sampling/](https://en.papernotes.org/NeurIPS2026/robotics/flash_efficient_visuomotor_policy_via_sparse_sampling/)  

## TL;DR
FLASH parameterizes robot action trajectories into a compact orthogonal Legendre polynomial coefficient space, expands the physical control horizon via temporal sparse sampling, initiates single-step Flow Matching from an informative history polynomial prior, and directly provides analytic velocity feed-forward to dramatically reduce low-level torque tracking errors.

## Background & Motivation
Generative visuomotor policies based on diffusion models (Diffusion Policy) and flow matching have become the dominant paradigm in robotic imitation learning. By effectively modeling complex multi-modal action distributions, they achieve remarkable success rates across diverse manipulation tasks. However, these models fundamentally rely on iterative multi-step denoising (DDPM/DDIM) or ordinary differential equation (ODE) numerical integration, incurring high inference latencies ranging from dozens to hundreds of milliseconds that conflict sharply with the real-time closed-loop control demands of physical robotic platforms.

To mitigate inference latency, prevailing acceleration approaches primarily focus on compressing the sampling steps (e.g., consistency models, diffusion distillation, and one-step flow matching). Yet, they still operate within the discrete action-chunk generation framework. In discrete chunking, policies are forced to predict short temporal horizons (e.g., $\sim 0.8$ seconds) to avoid error accumulation and environmental drift, necessitating frequent re-inference at high rates. Simply extending the prediction horizon triggers the curse of dimensionality, inflating the network output space and computational burden. Furthermore, discrete action chunks inherently suffer from inter-chunk trajectory jitter at splicing boundaries, and cannot furnish analytic velocity feed-forward for low-level torque controllers, having to rely on noisy numerical finite differences that compromise tracking accuracy.

The angle of attack in this work builds upon a fundamental physical property: robotic motions are inherently smooth and low-frequency, meaning a simple orthogonal polynomial basis can accurately represent a long trajectory segment with only a few coefficients. **Core idea: lift action sequences into an orthogonal Legendre polynomial coefficient space, apply temporal sparse sampling to cover multi-fold extended physical horizons with minimal dimensionality, initiate flow matching from history polynomial coefficients to enable single-step generation, and analytically differentiate polynomials to feed exact velocity signals directly to low-level torque controllers.**

## Method

### Overall Architecture
The FLASH execution pipeline consists of three core phases: history trajectory encoding, history-anchored flow generation, and analytic trajectory decoding. At the history stage, observed proprioceptive action sequences are fitted to Legendre basis functions using Tikhonov-regularized least squares to yield stable history polynomial coefficients. In the generative flow stage, multi-view visual embeddings concatenated with proprioception serve as global conditioning; instead of transporting from uninformative Gaussian noise, the Flow Transformer (DiT architecture) initiates the flow directly from the history polynomial coefficients and executes a single Euler step to predict future coefficients. At the trajectory decoding stage, the predicted coefficients are densely upsampled to arbitrary control frequencies, while their exact analytic derivatives directly supply desired velocity feed-forward signals to drive the joint torque controller.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view image stream + History actions"] --> B["Temporal sparse sampling & Legendre polynomial fitting<br/>Compress action trajectories into orthogonal coefficients"]
    B --> C["Two-tier boundary extension & KKT continuity correction<br/>Enforce C1 position and velocity kinematic boundary constraints"]
    C --> D["History-anchored flow matching & consistency loss<br/>Transport from history coefficients to future coefficients in a single step"]
    D --> E["Analytic differentiation & dense temporal upsampling<br/>Derive exact velocity feed-forward to drive torque control"]
    E --> F["High-frequency smooth control signals output"]
```

### Key Designs

**1. Sparse Temporal Sampling and Legendre Trajectory Representation: Decoupling Inference Frequency from Horizon**
Conventional policies linearly bind the physical prediction horizon to the network's output dimension. FLASH parameterizes the continuous action trajectory using shifted orthogonal Legendre polynomials $\{P_n(x)\}$ over normalized time $s = \frac{\tau - \tau_{\text{start}}}{\tau_{\text{end}} - \tau_{\text{start}}} \in [0, 1]$ as $\mathbf{a}(s) = \sum_{j=0}^K \mathbf{c}_j \Phi_j(s)$. The strict orthogonality of Legendre bases on $[-1, 1]$ (mapped to $[0, 1]$) guarantees well-conditioned Gram matrices, avoiding numerical instability and yielding balanced coefficient distributions across degrees. On top of this representation, FLASH introduces temporal sparse sampling with a stride of $k$: expert trajectories are subsampled at an interval of $k$ to yield $H_{\text{poly}}$ nodes, effectively spanning a physical horizon of $k \times H_{\text{poly}}$ steps. The optimal coefficients are obtained in closed form via ordinary least squares (OLS):
$$\mathbf{C}^\star = (\mathbf{S}^\top \mathbf{S})^{-1} \mathbf{S}^\top \mathbf{Q}$$
where $\mathbf{Q} \in \mathbb{R}^{H_{\text{poly}} \times d_a}$ is the sparse action matrix and $\mathbf{S} \in \mathbb{R}^{H_{\text{poly}} \times (K+1)}$ is the precomputed basis matrix. This strategy drastically lowers inference frequency by a factor of $1/k$ without expanding the network parameter scale.

**2. Two-Tier Extension and KKT Kinematic Continuity: Eliminating Inter-Chunk Jitter**
Fitting adjacent polynomial chunks independently introduces spatial or velocity discontinuities ($C^0 / C^1$ gaps) at chunk junctions. FLASH establishes a two-tier extension scheme to guarantee smooth execution. First, the fitting window is extended beyond the execution interval $T_a$ by $\mu_{\text{pre}}$ steps backward and $\mu_{\text{post}}$ steps forward, placing exact kinematic boundary anchors at $t+1$ and $t+T_a+1$. A closed-form Karush-Kuhn-Tucker (KKT) projection enforces $C^1$ continuity (position and velocity) on the unconstrained coefficients:
$$\mathbf{C}_{\text{c}}^\star = \mathbf{C}^\star - (\mathbf{S}^\top \mathbf{S})^{-1} \mathbf{A}^\top \left[ \mathbf{A} (\mathbf{S}^\top \mathbf{S})^{-1} \mathbf{A}^\top \right]^{-1} (\mathbf{A} \mathbf{C}^\star - \mathbf{b})$$
where $\mathbf{A}$ and $\mathbf{b}$ encode the boundary kinematic state constraints. Second, a fit padding of $\delta$ steps is appended to both ends of the fitting window. This pulls the boundary anchors away from the extreme endpoints of the Legendre basis where polynomials exhibit high boundary sensitivity, embedding the anchors into the stable interior of the window and completely removing mechanical execution jitter.

**3. History-Anchored Flow Matching with Consistency Loss: Enabling Accurate Single-Step Generation**
Standard flow matching policies transport from an uninformative standard Gaussian prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$, resulting in lengthy probability paths requiring multi-step ODE solvers. FLASH capitalizes on the strong temporal autocorrelation in robot motions by establishing a straight-line flow path directly originating from history polynomial coefficients $\mathbf{C}_h$. To resolve ill-conditioning when fitting over short history windows, Tikhonov regularization is incorporated: $\mathbf{C}_h = (\mathbf{S}_h^\top \mathbf{S}_h + \lambda_h \mathbf{I})^{-1} \mathbf{S}_h^\top \mathbf{a}_{\leq t}$. The linear flow path reads $\mathbf{C}_\tau = (1 - \tau)\mathbf{C}_h + \tau \mathbf{C}_1$, inducing a constant target vector field $\mathbf{v}^\star = \mathbf{C}_1 - \mathbf{C}_h$. To specialize the network for instantaneous single-step execution, FLASH incorporates a polynomial consistency loss:
$$\mathcal{L}_{\text{cons}} = \mathbb{E}_{\mathbf{C}_h, \mathbf{C}_1} \left\| \mathbf{C}_h + f_\theta(\mathbf{C}_h, 0, \mathbf{e}) - \mathbf{C}_1 \right\|_2^2$$
This term explicitly forces the model at $\tau=0$ to reach the target coefficients in a single Euler evaluation $\hat{\mathbf{C}}_1 = \mathbf{C}_h + f_\theta(\mathbf{C}_h, 0, \mathbf{e})$, completely eliminating discretization error in the $N_{\text{NFE}}=1$ regime.

**4. Analytic Velocity Feed-Forward for Torque Control: Native High-Frequency Low-Error Tracking**
Discrete action policies output only discrete position targets, forcing low-level controllers to estimate velocities via noisy backward numerical differences. In contrast, the continuous Legendre parameterization in FLASH allows for exact closed-form analytic differentiation:
$$\hat{\mathbf{v}}(s_i) = \frac{1}{T} \sum_{j=0}^K \hat{\mathbf{c}}_j \Phi_j'(s_i)$$
where $T = k H_{\text{poly}} / f_{\text{expert}}$ is the physical duration. This smooth, exact velocity is supplied directly as a feed-forward term to the Franka torque controller, native to 1000 Hz high-frequency execution without interpolation kinks. Furthermore, this formulation naturally supports post-hoc temporal scaling: setting evaluation stride $k_{\text{eval}}$ different from training stride $k_{\text{train}}$ modulates execution speed continuously from 0.5× to 1.33× with automatically scaled velocities, requiring zero retraining or architectural changes.

### Loss & Training
The overall training objective combines standard flow matching regression with the single-step consistency constraint:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{FM}} + \lambda_{\text{cons}} \mathcal{L}_{\text{cons}}$$
where $\mathcal{L}_{\text{FM}} = \mathbb{E}_{\tau \sim \mathcal{U}[0, 1], \mathbf{C}_h, \mathbf{C}_1} \| f_\theta(\mathbf{C}_\tau, \tau, \mathbf{e}) - (\mathbf{C}_1 - \mathbf{C}_h) \|_2^2$, with consistency weight $\lambda_{\text{cons}} = 1.0$. Perturbation noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_h^2 \mathbf{I})$ with $\sigma_h = 0.5$ is added to the history coefficients during training to enhance robustness against off-policy drift during deployment. All components (ResNet-18 vision backbone, condition projection, and DiT Flow Transformer) are trained end-to-end, while basis Gram matrices, OLS solvers, and KKT projection matrices are precomputed offline.

## Key Experimental Results

### Main Results
On five simulation tasks spanning RLBench, ManiSkill (Isaac Sim), and LIBERO (MuJoCo) on a Franka robot, all models are evaluated across 50 independent rollouts after 10k optimizer steps. FLASH achieves $\geq 92\%$ success across all five tasks with a single inference step ($N_{\text{NFE}}=1$), significantly outperforming all nine baseline policies.

| Method | NFE | Close Box | Pick Cube | Stack Cube | Open Drawer | Pick-Place Bowl | Mean Success (%) |
|---|---|---|---|---|---|---|---|
| Score-UNet | 100 | 44 | 58 | 24 | 2 | 8 | 27.2 |
| DDPM-UNet | 100 | 84 | 68 | 44 | 76 | 90 | 72.4 |
| DDIM-UNet | 40 | 80 | 74 | 42 | 76 | 92 | 72.8 |
| DDPM-DiT | 100 | 68 | 78 | 36 | 50 | 76 | 61.6 |
| FM-DiT | 10 | 70 | 92 | 46 | 36 | 68 | 62.4 |
| FM-UNet | 10 | 78 | 82 | 30 | 70 | 76 | 67.2 |
| ACT | 1 | 70 | 98 | 20 | 80 | 0 | 53.6 |
| VITA | 6 | 94 | 86 | 86 | 68 | 86 | 84.0 |
| A2A-Noise | 1 | 98 | 90 | 92 | 88 | 92 | 92.0 |
| FLASH-G (Gaussian Prior) | 10 | 70 | 94 | 82 | 62 | 88 | 79.2 |
| **FLASH (Ours)** | **1** | **100** | **98** | **96** | **92** | **98** | **96.8** |

In terms of inference latency evaluated on an NVIDIA RTX 5090 GPU for Stack Cube: FLASH incurs a total per-episode inference time of only **31.40 ms** (amortized to 0.32 ms per environmental step). This represents a **113×** speedup over DDPM-UNet, **175×** over Score-UNet (5476 ms), **5.1×** over the homologous FLASH-G (159 ms), and **2.2×** over the strongest single-step baseline A2A-Noise (69 ms).

### Ablation Study

**1. Boundary Fit Padding and KKT Continuity Correction (Close Box Task)**
To inspect the contribution of the two-tier boundary extension on smoothing trajectory boundaries, the success rates of different configurations are compared:

| Config | Success Rate (%) | Relative Change | Note |
|---|---|---|---|
| $\delta = 0$, no KKT continuity | 75.0 | baseline | Suffers from boundary discontinuity and endpoint fitting sensitivity |
| $\delta = 1$, no KKT continuity | 86.0 | +11.0 pp | Fit padding embeds anchors into the stable interior of Legendre window |
| $\delta = 1$ + KKT continuity (Full FLASH) | **97.5** | **+22.5 pp** | Closed-form KKT strictly enforces $C^1$ kinematic boundary continuity |

**2. Sparse Sampling Stride $k$ and Expressivity (Stack Cube Task)**
Fixing polynomial degree at $K=6$, sweeping temporal stride $k \in [1, 18]$:
- At $k=1$ (dense sampling), the lack of horizon expansion causes high inference frequency, accumulated drift, and severe motion jitter, yielding only **24%** success.
- In the range $k \in [3, 8]$, a wide sweet spot emerges where success rates remain $\geq 93\%$ ($k=4$ hits 96%, and $k=8$ achieves 98% while cutting per-call latency to 0.21 ms).
- For $k \geq 13$, success collapses ($k=15$ drops to 52%, $k=18$ plunges to 28%) due to expressivity limits of fixed-degree polynomials over long physical spans and lack of visual feedback (only $\sim 2.7$ inferences per episode).

**3. Analytic Velocity Feed-Forward (Low-Level Torque Control Tracking Error)**
Evaluating 9 checkpoints × 50 rollouts ($N=450$ paired runs), removing analytic velocity feed-forward (sending position only and relying on noisy numerical diff):
- Joint 7 (wrist) position tracking MAE jumps from **$1.33^\circ$ to $2.90^\circ$** (**$2.18\times$ degradation**, paired t-test $p < 10^{-100}$, Cohen's $d = 1.78$).
- In Pick Cube simulation, FLASH reduces the cumulative Integral of Absolute Error (IAE) to 1.80 $\text{deg}\cdot\text{s}$, compared to 12.23 $\text{deg}\cdot\text{s}$ for FM-DiT (**$6.8\times$ lower**).
- On the physical robot Insert Cube task with millimeter tolerance, FLASH attains **100% success rate**, leading 7 baselines by 47% on average (DDPM-UNet drops to 10% on hardware due to control jitter).

### Key Findings
- **History prior unlocks lossless single-step flow generation**: Compared to FLASH-G (which shares the exact same polynomial representation but starts from Gaussian noise), FLASH boosts success rates by 17.6 percentage points and cuts episode inference time by 5.1×, demonstrating that prior informativeness dictates the efficiency ceiling.
- **Consistency loss specializes single-step integration**: On Close Box, single-step Euler ($N_{\text{NFE}}=1$) reaches 80% success, surpassing intermediate multi-step integrations ($N_{\text{NFE}}=2/4/6$ at 54%~68%). This proves that $\mathcal{L}_{\text{cons}}$ specializes the vector field specifically for the $\tau=0$ one-step shortcut.
- **Training convergence is 4× faster**: FLASH reaches 96% success on Pick Cube in just 2,500 training steps, whereas ACT requires 10,000 steps to reach the same level, delivering a **$4\times$ training speedup**.

## Highlights & Insights
- **Synergy between polynomial parameterization and sparse sampling**: Fitting low-degree orthogonal polynomials on sparsely sampled nodes naturally decouples high-frequency robot control from low-frequency policy inference. A compact set of coefficients covers an extended physical horizon smoothly, breaking free from discrete action-chunk re-sampling latency.
- **Analytic derivatives empower torque control**: Unlike prior works that treat polynomials as planning heuristics or loss regularizers, FLASH closes the loop from polynomial differentiation to torque-level velocity feed-forward. Pure analytic differentiation completely eliminates discrete difference noise, drastically reducing hardware tracking errors.
- **Post-hoc execution speed modulation without retraining**: Because trajectories are mapped onto normalized time $s \in [0, 1]$, evaluating coefficients with varying strides $k_{\text{eval}}$ enables smooth execution scaling between 0.5× and 1.33× playback speeds, while velocity automatically scales inversely with time, providing zero-cost online speed adaptation.

## Limitations & Future Work
- **Static polynomial degree**: The polynomial degree is currently fixed at $K=6$ before training. For contact-rich, high-frequency tasks such as dexterous in-hand manipulation, low-degree polynomials may smooth out critical transient contact forces; dynamically predicting segment-wise degrees represents a promising extension.
- **Open-loop temporal speed modulation**: Although post-hoc speed scaling is flexible, $k_{\text{eval}}$ remains fixed throughout a single rollout. Designing a closed-loop policy that slows down during precision alignment and accelerates across open free space would further enhance efficiency and safety.

## Related Work & Insights
- **vs Diffusion Policy / Flow Matching**: Standard generative policies iteratively denoise from Gaussian noise in discrete action space, suffering from high latencies and boundary jitter. FLASH operates in Legendre coefficient space starting from history polynomials, producing smooth trajectories via single-step Euler inference and accelerating generation by 18× to 175×.
- **vs A2A-Noise**: A2A-Noise initiates flow matching from prior discrete chunks but remains bound to high-frequency inference, lacks temporal horizon extension, and cannot provide velocity feed-forward. FLASH models continuous functional coefficients, expands physical horizons by 4× via sparse sampling, and natively drives low-level torque control.
- **vs FlowMP / MPD / BEAST**: Previous spline/polynomial works either used derivatives solely as diffusion cost functions or required separate supervision for velocity and acceleration networks, inflating training costs. FLASH derives exact velocity feed-forward directly from position polynomial coefficients at zero extra training overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of orthogonal Legendre polynomials, sparse temporal sampling, history-anchored flow matching, and analytic torque feed-forward.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across five simulation benchmarks and two real-world manipulation tasks with extensive tracking error and timing analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Thorough mathematical formulations, clear problem framing, and meticulous ablation isolating individual architectural contributions.
- Value: ⭐⭐⭐⭐⭐ Dramatically slashes policy inference latency and improves hardware control smoothness, offering immediate practical utility for real-time robot learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs](realtime-vla_flash_speculative_inference_framework_for_diffusion-based_vlas.md)
- [\[CVPR 2026\] Efficient Hybrid SE(3)-Equivariant Visuomotor Flow Policy via Spherical Harmonics](https://en.papernotes.org/CVPR2026/robotics/efficient_hybrid_se3-equivariant_visuomotor_flow_policy_via_spherical_harmonics_/)
- [\[ECCV 2026\] ChronoFlow Policy: Unifying Past-Future Interaction Flow in Visuomotor Policy Learning](https://en.papernotes.org/ECCV2026/robotics/chronoflow_policy_unifying_past-future_interaction_flow_in_visuomotor_policy_lea/)
- [\[ICLR 2026\] Sparse Imagination for Efficient Visual World Model Planning](../../ICLR2026/robotics/sparse_imagination_for_efficient_visual_world_model_planning.md)
- [\[ICLR 2026\] Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning](../../ICLR2026/robotics/cosmos_policy_fine-tuning_video_models_for_visuomotor_control_and_planning.md)

</div>

<!-- RELATED:END -->
