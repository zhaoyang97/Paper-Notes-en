---
content_hash: 0c19192584779a81
description: '[NeurIPS 2026][Robotics][Continuous-Time World Models] Presents ODEWorld,
  a continuous-time latent world model built upon Physical-Time Flow (PT-Flow), which
  explicitly decouples static context from dynamics and applies direct first-order
  velocity supervision via Jacobian-vector products, reformulating future state prediction
  into compact ODE integration while eliminating representation collapse.'
tags:
- NeurIPS 2026
- Robotics
- Continuous-Time World Models
- Physical-Time Flow
- Ordinary Differential Equations
- Dynamical Representation Decoupling
- Robotic Policy Learning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/odeworld_a_continuous_predictive_architecture_via_physical_time_flow/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/odeworld_a_continuous_predictive_architecture_via_physical_time_flow/) for clean math rendering, diagrams, and cross-venue search.

# ODEWorld: A Continuous Predictive Architecture via Physical-Time Flow

**Conference**: NeurIPS 2026  
**arXiv**: [2607.27924](https://arxiv.org/abs/2607.27924)  
**Code**: [https://github.com/AIR-Zhan/ODEWorld](https://github.com/AIR-Zhan/ODEWorld)  
**Area**: Robotics  
**Keywords**: Continuous-Time World Models, Physical-Time Flow, Ordinary Differential Equations, Dynamical Representation Decoupling, Robotic Policy Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/odeworld_a_continuous_predictive_architecture_via_physical_time_flow/](https://en.papernotes.org/NeurIPS2026/robotics/odeworld_a_continuous_predictive_architecture_via_physical_time_flow/)  

## TL;DR
Presents ODEWorld, a continuous-time latent world model built upon Physical-Time Flow (PT-Flow), which explicitly decouples static context from dynamics and applies direct first-order velocity supervision via Jacobian-vector products, reformulating future state prediction into compact ODE integration while eliminating representation collapse.

## Background & Motivation
In the physical world we inhabit, space and time are fundamentally continuous, with object motions, physical interactions, and collisions strictly governed by continuous-time physical laws. Despite this, contemporary predictive world models and generative simulators almost exclusively rely on discrete-time modeling paradigms, slicing continuous physics into sequences of static image frames or discrete control steps. Such discrete-time formulations are inherently inflexible when handling irregularly sampled observations, dropped frames, or varying control frequencies, often forcing models to act as superficial "video-mimicking" systems that struggle to internalize intrinsic, higher-order physical dynamics.

In latent world modeling (such as the JEPA family), where predictive planning is conducted within compact representation spaces to enhance computational efficiency, discrete predictors and encoders are coupled through contrastive or reconstruction objectives, exposing the model to the persistent hazard of representation collapse. Existing solutions attempt to mitigate collapse by imposing external manifold straightening or rank regularizations, yet these often come at the severe expense of representational expressiveness. On the other hand, classic continuous dynamical formulations such as Neural ODEs typically rely on computationally expensive adjoint state methods for backpropagation, which scale poorly, exhibit numerical instability on high-dimensional visual observations, and suffer from noise caused by static visual elements (such as background textures and persistent lighting) that violate idealized ODE assumptions.

This paper tackles the challenge from a fresh perspective: temporal evolution in the physical world should be governed by a continuous latent velocity field over actual physical time, from which static context must be strictly isolated. **Core idea: Introduce Physical-Time Flow (PT-Flow) and the ODEWorld architecture, decoupling static context via conditioned cross-attention to isolate a single-token pure dynamic latent, and directly supervising the velocity field via Jacobian-vector products (JVP) to bypass adjoint backpropagation and representation collapse, recasting future prediction as ordinary differential equation integration over arbitrary time horizons.**

## Method

### Overall Architecture
ODEWorld projects high-dimensional observation streams into a continuous dynamical manifold, utilizing off-the-shelf ODE numerical solvers to conduct lightweight forward rollouts and backward time integration. The pipeline consists of three coordinated phases: first, a frozen pre-trained DINOv2 vision backbone extracts rich spatial state features from raw observations; next, an initial-state-conditioned dynamics encoder decouples static context to distill pure time-evolving dynamical representations into a compact single-token latent; finally, a 3-layer MLP parameterizes the continuous latent velocity field, allowing standard numerical integrators (e.g., RK4) to compute states at arbitrary continuous time offsets, which are subsequently decoded back into high-fidelity image sequences or leveraged directly as subgoal guidance for downstream robot policies.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial observation x0 and current observation xt"] --> B["Frozen DINOv2 visual backbone<br/>extracts states s0 and st"]
    B --> C["Dynamical representation decoupling<br/>cross-attention extracts pure dynamic latent zt"]
    C --> D["Direct first-order velocity supervision<br/>JVP projection with Savitzky-Golay target"]
    D --> E["Continuous physical-time flow integration<br/>ODE solver integrates velocity field to compute zτ"]
    E --> F["Dual decoding & downstream control<br/>reconstructs video frames / guides policy learning"]
```

### Key Designs

**1. Dynamical representation decoupling: isolating static context into a single-token ODE latent space**
Raw visual feature spaces contain substantial static context, background scenery, and non-ODE-compatible pixel variations. Forcing a continuous vector field to fit these static details destabilizes dynamics learning and induces severe trajectory jitter. To isolate pure temporal changes, ODEWorld introduces an initial-state-conditioned dynamics encoder $f_{\text{dyn}}$ and decoder $g_{\text{dyn}}$. The encoder uses learnable query tokens to cross-attend to both the current state $s_t$ and the initial anchor state $s_0$, compressing the $16 \times 16 \times 768$ spatial DINO feature into an extremely compact single-token latent $z_t \in \mathbb{R}^{1 \times 768}$. Conversely, the decoder takes $s_0$ as query and $z_t$ as keys/values, explicitly requiring the model to reconstruct the current observation state $s_t$ by fusing static reference context with dynamic offset latents:

$$\mathcal{L}_{\text{dyn-recon}} = \mathbb{E}_{s_0, s_t \sim \mathcal{D}} \| g_{\text{dyn}}(f_{\text{dyn}}(s_t; s_0); s_0) - s_t \|^2$$

**2. Direct first-order velocity supervision: JVP projection and Savitzky-Golay differentiation**
Traditional Neural ODEs rely on adjoint equations to backpropagate through lengthy numerical integration paths, which is computationally expensive and prone to gradient vanishing or explosion. JEPA-style consistency losses also frequently collapse toward trivial representations. Under PT-Flow, the time derivative of the latent representation is analytically expressed via the chain rule as $\dot{z}_t = \frac{\partial f_{\text{dyn}}(s_t; s_0)}{\partial s_t} \cdot \dot{s}_t$ (since the anchor $s_0$ is time-invariant, $\frac{ds_0}{dt} = 0$). This derivative is evaluated efficiently in closed form via a Jacobian-vector product (JVP). To compute a clean, noise-free observation derivative $\dot{s}_t$, standard finite differences are replaced with a 5-tap Savitzky-Golay local polynomial regression filter $w = \frac{1}{10}[-2, -1, 0, 1, 2]$. This analytical target allows direct regression on the velocity field $v_\theta$ without executing any ODE solver during training:

$$\mathcal{L}_v = \mathbb{E}_{s_0, s_t \sim \mathcal{D}, t} \left\| v_\theta(z_t, t; z_0, c) - \text{sg}\left(\text{JVP}(f_{\text{dyn}}(s_t; s_0), \dot{s}_t)\right) \right\|^2$$

**3. Normalized physical-time flow and lightweight neural velocity field parameterization**
To ensure consistent numerical stability across varying trajectory lengths and interaction dynamics, physical time $t$ is normalized by horizon length $L$ into a rescaled time $\tau = t / L \in [0, 1]$. Once the task goal condition $c$ is attained, future states remain stationary and the velocity field is constrained to zero. The velocity network $v_\theta(z_t, \tau; z_0, c)$ is parameterized by a lightweight 3-layer MLP. The state representations $z_t, z_0$ and target condition $c$ (goal latent or cross-attention text embedding) are concatenated as inputs, while continuous time $\tau$ modulates hidden activations via Feature-wise Linear Modulation (FiLM) layers. During inference, off-the-shelf ODE solvers (e.g., RK4) perform integration:

$$z_\tau = z_0 + \int_0^\tau v_\theta(z_t, t; z_0, c) dt$$

This formulation enables millisecond-level rollout latency, arbitrary temporal resolution for video frame interpolation, and reversible dynamics ($v_\tau \to -v_\tau$) for bidirectional video synthesis.

### Loss & Training
Training proceeds in two modular stages. Stage 1 pre-trains a visual observation decoder $g_{\text{obs}}$ on frozen DINOv2 features using a combination of L1 loss, LPIPS perceptual loss, and PatchGAN adversarial loss. Once trained, $f_{\text{obs}}$ and $g_{\text{obs}}$ are kept frozen. Stage 2 trains the dynamics autoencoder and the latent velocity field jointly by minimizing the combined objective:

$$\mathcal{L} = \lambda_{\text{rec}} \mathcal{L}_{\text{dyn-recon}} + \lambda_v \mathcal{L}_v$$

Setting $\lambda_{\text{rec}} = 1$ and $\lambda_v = 1$ consistently yields robust optimization without sensitive tuning. Training is distributed across 8 NVIDIA A100 GPUs, with inference benchmarks measured on a single A100 GPU.

## Key Experimental Results

### Main Results
On the LIBERO simulation benchmark, ODEWorld is compared against state-of-the-art latent world models that support image reconstruction (LDP and V-JEPA 2) on short-horizon (16 frames) and long-horizon (64 frames) video synthesis quality and rollout latency:

| Method | Short @16f PSNR↑ | Short @16f LPIPS↓ | Short Latency(s)↓ | Long @64f PSNR↑ | Long @64f LPIPS↓ | Long Latency(s)↓ |
|---|---|---|---|---|---|---|
| LDP | 16.33 | 0.489 | 1.104 | 16.27 | 0.461 | 3.953 |
| V-JEPA 2 | 17.60 | 0.157 | 0.123 | 16.47 | 0.166 | 0.619 |
| **ODEWorld (Ours)** | **20.53** | **0.109** | **0.030** | **19.46** | **0.134** | **0.072** |

For downstream robotic control, ODEWorld is evaluated across the 10 long-horizon tasks of LIBERO-LONG (averaged over 3 random seeds) and 4 real-world manipulation tasks on a bi-manual AgileX humanoid platform:

| Benchmark / Task | Baseline Policy (GLCBC / X-VLA) | Prior SOTA (VPP / SuSIE) | ODEWorld Sequential Subgoals |
|---|---|---|---|
| LIBERO-LONG Average Success Rate | 78.0% | 81.0% (VPP) / 76.3% (SuSIE) | **83.6%** |
| Real Robot: Shrimp-to-pot | 80% (X-VLA) | - | **90%** |
| Real Robot: Mouse packing | 60% (X-VLA) | - | **80%** |
| Real Robot: Pen insertion | 30% (X-VLA) | - | **70%** |
| Real Robot: Bi-manual rearrangement | 50% (X-VLA) | - | **80%** |
| **Real Robot Average Success Rate** | 55% | - | **80%** (+25% absolute gain) |

### Ablation Study
Ablations on video prediction evaluate the impact of dynamical representation decoupling, first-order velocity supervision, token capacity, and stop-gradient mechanisms:

| Configuration | Short @16f PSNR↑ | Short @16f LPIPS↓ | Short FPS↑ | Long @64f PSNR↑ | Long @64f LPIPS↓ | Long FPS↑ |
|---|---|---|---|---|---|---|
| **ODEWorld (Full Model)** | 20.53 | **0.109** | **33.67** | 19.46 | **0.134** | **13.83** |
| w/o dynamical decoupling | **20.65** | 0.127 | 7.30 | **19.53** | 0.212 | 2.29 |
| w/o first-order supervision (consistency loss) | 12.71 | 0.751 | 33.67 | - (diverged) | - (diverged) | - |
| Token capacity increased to 4 | 20.99 | 0.114 | - | 19.68 | 0.148 | - |
| w/o detach in velocity learning | 21.18 | 0.107 | - | 20.00 | 0.123 | - |

In representation collapse diagnostics using centered RankMe effective rank (latent dimension 768 / 1024), V-JEPA 2 drops to an effective rank of 203.7 and DINOv2 CLS features measure 376.1. In contrast, ODEWorld consistently sustains an effective rank between 413.9 and 439.5 across all planning horizons $h \in \{1, 4, 8, 16, 32\}$, averaging **425.2**, quantitatively verifying that ODEWorld is completely immune to representation collapse.

### Key Findings
- Dynamical representation decoupling is indispensable for temporal smoothness and computational speed. Without decoupling, the velocity field is overwhelmed by static visual details, collapsing inference throughput from 33.7 to 7.3 FPS in short rollouts (and 13.8 to 2.3 FPS in long rollouts) and severely degrading long-horizon perceptual fidelity (LPIPS increases from 0.134 to 0.212).
- Traditional multi-step consistency losses completely fail to converge over extended horizons due to the rigid entanglement of reconstructability and ODE plannability, whereas direct first-order supervision cleanly separates these learning objectives.
- A single 768-dimensional latent token is fully sufficient to capture complex interaction dynamics; expanding the token count to 4 yields negligible performance gains, corroborating that physical dynamics reside in an intrinsically low-dimensional manifold.

## Highlights & Insights
- **Adjoint-free ODE optimization via JVP projection**: Mathematical derivation maps observation derivatives $\dot{s}_t$ directly onto target latent velocities $\dot{z}_t$, reducing continuous dynamics training to instantaneous regression and completely circumventing the memory blowup and numerical instability of backpropagating through ODE solvers.
- **Orthogonal separation of dynamics and static context**: Conditioning the encoder and decoder on the anchor frame $s_0$ forces the latent $z_t$ to function strictly as a time-varying motion residual, preventing background elements from contaminating the velocity field.
- **Inherent temporal continuity and bidirectional symmetry**: Free from fixed-step autoregressive limits, ODEWorld naturally achieves continuous-time temporal super-resolution, frame interpolation, and physically plausible backward rollouts simply by reversing integration velocity ($v_\tau \to -v_\tau$).

## Limitations & Future Work
- Experimental verification is currently centered on manipulation benchmarks (LIBERO and AgiBot-World with ~30K trajectories); training on broader open-domain video datasets will be necessary to test scaling limits.
- Feature extraction relies on a static DINOv2 encoder that lacks temporal awareness, requiring a Savitzky-Golay smoothing filter to suppress observation noise; exploring end-to-end temporal vision backbones could further refine velocity fidelity.
- The present formulation does not condition the velocity field directly on high-frequency robot actions, focusing primarily on state and goal guidance; integrating action conditioning represents an important future milestone for closed-loop embodied control.

## Related Work & Insights
- **vs JEPA Architectures (V-JEPA 2 / LeWorldModel)**: JEPA methods model future transitions in discrete latent spaces and struggle with representation collapse, requiring auxiliary contrastive penalties or heuristic manifold straighteners. ODEWorld incorporates continuous physical flow and first-order derivative supervision, naturally sustaining an effective rank more than double that of V-JEPA 2.
- **vs Video Diffusion Models (LDP / RoboDreamer)**: Video diffusion models perform expensive multi-step denoising in pixel or VAE spaces, requiring multiple seconds to synthesize a 64-frame sequence while remaining susceptible to visual drift. ODEWorld integrates dynamics within a compact single-token vector field, producing 64-frame predictions in 0.072 seconds (>50× faster) with strict physical consistency.
- **vs Classic Neural ODEs / Latent ODEs**: Conventional Neural ODE frameworks depend on backpropagation through numerical integrators via the adjoint state method, which struggles to scale to video observations. ODEWorld uses Savitzky-Golay filtering and JVP projection to supervise local vector fields directly, uniting continuous ODE elegance with scalable, stable training.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of continuous physical-time flow, single-token dynamic decoupling, and JVP first-order supervision, breaking free from discrete-time assumptions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated through manifold geometry visualizations, RankMe collapse diagnostics, video prediction benchmarks, and real-world bi-manual robotic manipulation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, clear architectural design, and coherent narrative structure.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational continuous predictive paradigm for embodied world modeling, temporal super-resolution, and real-time robotic policy guidance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Frequency-Aware Flow Matching for Continuous and Consistent Robotic Action Generation](https://en.papernotes.org/NeurIPS2026/robotics/frequencyaware_flow_matching_for_continuous_and_consistent_robotic_action_genera/)
- [\[ICLR 2026\] Scalable Exploration for High-Dimensional Continuous Control via Value-Guided Flow](../../ICLR2026/robotics/scalable_exploration_for_high-dimensional_continuous_control_via_value-guided_fl.md)
- [\[NeurIPS 2026\] Generative Control as Optimization: Time Unconditional Flow Matching for Adaptive and Robust Robotic Control](https://en.papernotes.org/NeurIPS2026/robotics/generative_control_as_optimization_time_unconditional_flow_matching_for_adaptive/)
- [\[AAAI 2026\] Continuous Vision-Language-Action Co-Learning with Semantic-Physical Alignment for Behavioral Cloning](../../AAAI2026/robotics/continuous_vision-language-action_co-learning_with_semantic-.md)
- [\[NeurIPS 2026\] Differentiable Nonlinear Model Predictive Control](differentiable_nonlinear_model_predictive_control.md)

</div>

<!-- RELATED:END -->
