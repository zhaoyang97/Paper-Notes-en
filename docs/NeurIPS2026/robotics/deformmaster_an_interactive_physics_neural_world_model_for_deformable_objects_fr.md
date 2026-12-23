---
title: >-
  [Paper Note] DeformMaster: An Interactive Physics-Neural World Model for Deformable Objects from Videos
description: >-
  [NeurIPS 2026][Others][Deformable Objects] DeformMaster builds an interactive physics-neural world model for deformable objects from video observations by unifying differentiable MPM, neural velocity residuals, distributed compliant actuators, and mixture-of-experts constitutive laws driving 3D Gaussians.
tags:
  - NeurIPS 2026
  - Others
  - World Model
  - Deformable Objects
  - Physics-Informed Neural Networks
date: 2026-10-29
content_hash: 2312a300e58732a7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/) for clean math rendering, diagrams, and cross-venue search.

# DeformMaster: An Interactive Physics-Neural World Model for Deformable Objects from Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09586](https://arxiv.org/abs/2605.09586)  
**Area**: Robotics  
**Keywords**: Interactive World Model, Deformable Object Dynamics, Physics-Neural Network, Distributed Compliant Actuators, Mixture of Constitutive Experts  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/](https://en.papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/)  

## TL;DR
DeformMaster transforms phone-captured or multi-view interaction videos into an online interactive physics-neural world model, combining differentiable Material Point Method (MPM) rollouts with neural velocity residuals, distributed compliant actuation, and a mixture of constitutive experts to drive high-fidelity 4D Gaussian appearance under novel interactions.

## Background & Motivation
Building world models for deformable objects is a cornerstone of embodied AI and interactive physical scene synthesis. For an autonomous agent to plan and manipulate soft, flexible objects in the physical world, it must predict not merely static visual appearance or passive motion, but causal dynamic trajectories conditioned on explicit interactions. However, deformable linear (e.g., ropes), planar (e.g., cloths), and volumetric (e.g., soft toys) objects evolve in high-dimensional state spaces governed by complex continuum mechanics, distributed strain, non-linear constitutive laws, and contact interactions, making state estimation and future forward rollout from visual observations notoriously difficult.

Existing paradigms suffer from fundamental physical or visual shortcomings when scaled to interactive real-world settings. Pure physics-based digital twins (such as PhysTwin and Spring-Gaus) fit analytical physics substrates to visual inputs; however, rigid simulator assumptions struggle with real-world phenomena beyond idealized constitutive models, and injecting noisy vision-derived hand tracks as hard pointwise constraints introduces explosive velocity spikes that cause numerical simulation divergence. On the other hand, generative 4D video diffusion models and purely learned neural simulators (e.g., graph neural networks) offer strong visual expressiveness, but lack explicit action conditioning and reliable physical conservation, frequently drifting or hallucinating unphysical dynamics during long-horizon interaction rollouts.

Bridging this gap requires unifying structured continuum physics with flexible neural representations and robust interaction grounding. **Core idea: integrate a differentiable Material Point Method backbone with Eulerian-Lagrangian neural velocity residuals to absorb modeling error, employ distributed compliant actuators to filter tracking noise and transmit bulk continuum motion, use a spatially varying mixture of constitutive experts for heterogeneous material response, and drive 3D Gaussian Splatting via incremental skinning for online interactive 4D rendering.**

## Method

### Overall Architecture
DeformMaster unifies interactive physics-neural dynamics with physics-grounded 4D appearance within a single world modeling framework. Given input RGB(-D) video sequences capturing object interactions, an offline foundation model pipeline extracts object segmentation masks, hand controller masks, and dense 3D point trajectories. The object is discretized into internal material particles and surface appearance particles. Dynamics rollout operates on the compact material state through four coupled mechanisms: physics rollout, neural residual correction, distributed compliant actuation, and constitutive expert blending. The predicted particle trajectory then drives 3D Gaussian Splatting (3DGS) appearance via incremental Linear Blend Skinning (LBS), enabling real-time (>15 fps) novel-view rendering and interactive action rollout.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Interaction Videos<br/>Extract dense point clouds, 3D tracks, and hand anchors"] --> B["Physics-Neural Particle-Grid Dynamics<br/>Differentiable MPM advances macro state to tentative solution"]
    B --> C["Neural Velocity Residual Block<br/>PointNet encoder and grid-node decoder correction"]
    C --> D["Distributed Compliant Actuators<br/>Spring-damper coupling absorbs noise and distributes force"]
    D --> E["Mixture of Constitutive Experts<br/>Spatially varying blend of NH, Corotated, and StVK laws"]
    E --> F["Physics-Grounded 4D Appearance<br/>Incremental LBS drives 3D Gaussians for novel-view rendering"]
```

### Key Designs

**1. Physics-Neural Particle-Grid Dynamics: Reconciling Structured Physics with Real-World Residuals**

While differentiable Material Point Method (MPM) simulations provide stable, structured priors for continuum dynamics, idealized hyperelastic laws cannot fully capture real-world friction, damping, and unmodeled boundary contact effects. Conversely, unconstrained neural dynamics models drift rapidly. DeformMaster proposes Physics-Neural Particle-Grid Dynamics (PNPGD) to decompose state transitions into an explicit physics backbone and a bounded neural residual:

$$\mathcal{F}_{\theta, \phi} = \mathcal{P}_{\theta} \oplus \mathcal{R}_{\phi}$$

First, the differentiable MPM operator advances particle positions, velocities, deformation gradients, and affine momentum matrices over one video frame under current material parameters $\theta$ to produce a tentative state $\tilde{s}_{t+1} = \mathcal{P}_{\theta}^{\text{MPM}}(s_t, a_t)$. Next, the residual block $\mathcal{R}_{\phi}$ processes the post-MPM particle state, current state, and short kinematic history $h_t$. A PointNet extracts Lagrangian particle features $\mathbf{f}_p$, and a coordinate-conditioned MLP with Fourier positional encoding predicts Eulerian grid corrections $\mathbf{u}_g = \alpha \cdot \tanh(\cdot)$, which are interpolated back to particles via MPM's cubic B-spline weights:

$$\Delta \mathbf{v}_{p} = \sum_{g \in \mathcal{N}_{p}} w_{p,g} \, \mathbf{u}_{g}$$

The residual updates particle velocities and positions ($\mathbf{v}_{p}^{t+1} = \tilde{\mathbf{v}}_{p}^{t+1} + \Delta \mathbf{v}_{p}$, $\mathbf{x}_{p}^{t+1} = \tilde{\mathbf{x}}_{p}^{t+1} + \Delta \mathbf{v}_{p} \Delta t$) while leaving the deformation gradient $\mathbf{F}_p^{t+1}$ and affine matrix $\mathbf{C}_p^{t+1}$ governed by the physical solver. The tanh saturation parameter $\alpha$ strictly bounds residual velocity, ensuring that neural corrections act as local perturbations rather than unconstrained state predictors.

**2. Distributed Compliant Actuators: Filtering Noise and Actuating Bulk Continuum Deformation**

Vision-derived hand or end-effector tracks are inherently sparse and noisy. Direct application of rigid Dirichlet boundary conditions injects high-frequency tracking errors as instantaneous velocity spikes, leading to catastrophic numerical divergence (especially in volumetric soft bodies). Furthermore, isolated point constraints only pull immediate particle neighbors, failing to excite realistic bulk deformation. Distributed Compliant Actuators (DCA) resolve this via compliant spring-damper coupling distributed across a finite contact patch $\mathcal{N}(p)$:

$$\mathbf{a}_{p} = n_{p}^{-1/2} \sum_{c \in \mathcal{N}(p)} \Big[ k_{p} \big( (\mathbf{x}_{c} - \mathbf{x}_{p}) - \mathbf{o}_{p,c}^{0} \big) + k_{d} (\mathbf{v}_{c} - \mathbf{v}_{p}) \Big]$$

where $k_p$ and $k_d$ represent stiffness and damping gains, $\mathbf{x}_c, \mathbf{v}_c$ denote actuator anchor states, $\mathbf{o}_{p,c}^{0}$ is the initial rest offset, and $n_p = |\mathcal{N}(p)|$. The $n_p^{-1/2}$ normalization prevents artificial force accumulation over overlapping anchor influences. Compliance buffers tracking jitter into smooth elastic forces, while spatial distribution spreads external actuation across a contiguous continuum patch, enabling robust hand-continuum interaction.

**3. Mixture of Constitutive Experts: Capturing Heterogeneous Material Responses**

Real-world deformable objects exhibit spatial heterogeneity (e.g., stuffed plush toys containing soft interior stuffing and stiffer outer fabric). A single global constitutive law cannot model varying shear, bending, and volume-preserving behaviors across different object parts. DeformMaster introduces a Mixture of Constitutive Experts (MoCE), parameterizing the first Piola–Kirchhoff stress tensor $\mathbf{P}_{\text{mix}}$ as a convex combination of canonical hyperelastic models:

$$\mathbf{P}_{\text{mix}}(\mathbf{F}_{p}; E_{p}, \nu_{p}) = \sum_{k \in \{\text{NH}, \text{Cor}, \text{StVK}\}} w_{k,p} \, \mathbf{P}_{k}(\mathbf{F}_{p}; E_{p}, \nu_{p})$$

The expert dictionary spans Neo-Hookean (NH), fixed Corotated (Cor), and St. Venant–Kirchhoff (StVK) models with shared Young's modulus $E_p$ and Poisson's ratio $\nu_p$. To prevent overfitting and maintain spatial smoothness, persistent material patch anchors are sampled via farthest-point sampling on the initial geometry. Each particle interpolates patch logits using inverse-distance weighting $\beta_{p,c}$ and applies Softmax normalization to yield continuous per-particle expert weights $w_{k,p}$. This allows the continuum to adaptively exhibit heterogeneous elasticity across regions.

**4. Physics-Grounded 4D Appearance: Efficient Online Rendering via Incremental Skinning**

Interactive simulation requires dynamic novel-view synthesis without retraining or per-frame appearance re-optimization. DeformMaster initializes a 3D Gaussian Splatting field on the first frame and binds each Gaussian to surrounding material particles. Rather than globally re-skinning Gaussians from a canonical rest state at every timestep, the bridge $\mathcal{B}_{\psi}$ employs incremental Linear Blend Skinning (LBS), advancing Gaussian positions and orientations step-by-step using relative particle displacements from the preceding frame:

$$\mathbf{x}_{g}^{t+1} = \mathbf{x}_{g}^{t} + \sum_{p} w_{g,p} (\mathbf{x}_{p}^{t+1} - \mathbf{x}_{p}^{t})$$

This incremental formulation maintains tight alignment with non-linear deformations, circumvents expensive global coordinate mappings, and allows the online playground to sustain synchronized novel-view rendering at over 15 fps.

### Loss & Training
The framework is optimized end-to-end under a joint dynamics and appearance loss:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{track}} \mathcal{L}_{\text{track}} + \lambda_{\text{shape}} \mathcal{L}_{\text{shape}} + \lambda_{\text{len}} \mathcal{L}_{\text{len}} + \lambda_{\text{rgb}} \mathcal{L}_{\text{rgb}} + \lambda_{\text{reg}} \|\Delta \mathbf{v}\|^{2}$$

where $\mathcal{L}_{\text{track}}$ aligns 3D particle trajectories with vision-tracked points, $\mathcal{L}_{\text{shape}}$ minimizes bidirectional Chamfer distance, and $\mathcal{L}_{\text{len}}$ preserves local edge lengths. 

The optimization proceeds in three coupled stages:
1. **Stages 1 & 2 (Alternating Dynamics and DCA Gain Search)**: Material parameters and neural residual weights are first optimized under dynamics loss with default DCA gains. Next, the warm-started simulator is used to optimize stiffness and damping $(k_p, k_d)$ via derivative-free CMA-ES (Covariance Matrix Adaptation Evolution Strategy). The updated gains are then locked in to refine the material fields and neural residual.
2. **Stage 3 (Appearance Initialization and RGB-Guided Refinement)**: First-frame 3D Gaussians are fitted to multi-view RGB frames. Subsequently, the Gaussians are frozen, and the system performs 30 additional refinement iterations using a masked $\ell_1$ photometric loss $\mathcal{L}_{\text{rgb}}$. The photometric gradients backpropagate through the differentiable LBS operator directly into particle trajectories and the neural residual network, refining physical parameters via visual texture details.

## Key Experimental Results

### Main Results
Evaluation was conducted on 20 real-world deformable sequences from the PhysTwin benchmark, encompassing 3 linear (ropes), 9 planar (cloths, packaging), and 8 volumetric (stuffed toys) objects captured with multi-view calibrated RGB-D cameras at 30 fps. Baselines include PhysTwin, Spring-Gaus, and GS-Dynamics.

| Method | Future Dynamics IoU ↑ | Future Dynamics Chamfer ↓ | Future Dynamics Track ↓ | Future Appearance PSNR ↑ | Future Appearance SSIM ↑ | Future Appearance LPIPS ↓ |
|---|---|---|---|---|---|---|
| PhysTwin (Jiang et al., 2025) | 0.734 | 0.012 | **0.023** | 25.16 | 0.935 | 0.061 |
| Spring-Gaus (Zhong et al., 2024) | 0.464 | 0.062 | 0.094 | 22.49 | 0.924 | 0.113 |
| GS-Dynamics (Zhang et al., 2024b) | 0.498 | 0.041 | 0.070 | 22.54 | 0.924 | 0.097 |
| **DeformMaster (Ours)** | **0.748** | **0.011** | 0.024 | **25.41** | **0.936** | **0.061** |

*Note: Chamfer distance and Track errors are reported in real-space meters; appearance metrics evaluate unseen test frames deformed from identical first-frame Gaussians.*

The per-category breakdown highlights domain-specific performance across topologies:

| Category | Method | Mask IoU ↑ | Chamfer Distance ↓ | Track Error ↓ |
|---|---|---|---|---|
| **Linear Objects (n=3)** | PhysTwin<br/>**DeformMaster (Ours)** | 0.658<br/>**0.721** | 0.007<br/>**0.005** | 0.013<br/>**0.010** |
| **Planar Objects (n=9)** | PhysTwin<br/>**DeformMaster (Ours)** | 0.738<br/>**0.748** | **0.013**<br/>**0.013** | **0.028**<br/>0.032 |
| **Volumetric Objects (n=8)** | PhysTwin<br/>**DeformMaster (Ours)** | 0.748<br/>**0.756** | 0.013<br/>**0.012** | 0.021<br/>**0.020** |

### Ablation Study
Ablations on the benchmark isolate the individual contributions of PNPGD, DCA, MoCE, and RGB-guided dynamics refinement (Chamfer and Track reported in units of $10^{-2}$):

| Ablation Setting | Variant | Mask IoU ↑ | Chamfer ($10^{-2}$) ↓ | Track ($10^{-2}$) ↓ | PSNR ↑ | Note |
|---|---|---|---|---|---|---|
| **Full Model** | **Ours (Full System)** | **0.748** | **1.14** | **2.40** | **25.41** | Full proposed architecture |
| **Residual Architecture** | MLP Residual<br/>GNN Residual<br/>No Residual (MPM Only) | 0.735<br/>0.715<br/>0.656 | 1.27<br/>1.44<br/>2.12 | 2.59<br/>2.78<br/>3.94 | 25.16<br/>24.68<br/>23.90 | Omitting residual doubles Chamfer error; particle-grid outperforms MLP/GNN |
| **Actuator Coupling** | Rigid Coupling†<br/>Single Actuator Point | 0.713<br/>0.561 | 1.44<br/>3.08 | 3.25<br/>6.19 | 24.51<br/>22.32 | Rigid constraints diverged on 9/20 sequences (100% volumetric failure) |
| **Constitutive Law** | Single Neo-Hookean | 0.658 | 1.94 | 3.75 | 23.84 | Fails to capture non-homogeneous elasticity |
| **Refinement Stage** | Dynamics Loss Only | 0.745 | 1.16 | 2.43 | 25.32 | Lacks photometric boundary fine-tuning |

*† Rigid variant metrics are averaged strictly over the 11 surviving sequences; all 8 volumetric sequences diverged at iteration 0 under rigid constraints.*

### Key Findings
- **Residual Correction is Indispensable**: Pure MPM without residual correction suffers a steep degradation in Chamfer error ($2.12 \times 10^{-2}$ vs. $1.14 \times 10^{-2}$), demonstrating that unmodeled contact and non-linear damping in real video cannot be captured by analytical models alone. The particle-grid residual outperforms unstructured MLP and GNN baselines due to its grid-level spatial smoothing.
- **Compliance Prevents Numerical Blow-Up**: Replacing compliant spring coupling with hard Dirichlet constraints causes immediate simulation divergence (NaN) across all 8 volumetric soft bodies. Meanwhile, collapsing distributed actuation into a single point constraint fails to generate bulk deformation, spiking Track error to $6.19 \times 10^{-2}$.
- **MoCE Overcomes Homogeneity Limitations**: Replacing MoCE with a global Neo-Hookean model causes IoU to plummet by 0.09, proving that spatial mixtures of constitutive laws are necessary for complex multi-material objects.
- **Planar Thin-Shell Challenge**: On planar cloth objects, PhysTwin achieves slightly lower Track error (0.028 vs. 0.032). This reveals that background Eulerian grids in MPM provide weaker inductive biases for zero-thickness bending/shearing than explicit spring-mass topology networks.

## Highlights & Insights
- **Pragmatic Boundary Between Physics and Learning**: Instead of treating neural networks as black-box dynamic simulators, DeformMaster restricts the neural component to velocity corrections $\Delta \mathbf{v}_p$, while keeping deformation gradient tensors $\mathbf{F}_p$ strictly bound to continuum mechanics. This preserves conservation laws while retaining real-world adaptivity.
- **Sim-to-Real Interaction Grounding**: Modeling noisy hand tracks through distributed spring-damper patches addresses a persistent vulnerability in vision-to-physics pipelines, offering a robust blueprint for real-world robotic manipulation and virtual interaction.
- **Photometric Gradients Refine Dynamics**: Backpropagating masked RGB reconstruction losses through differentiable LBS into physical simulation particles demonstrates how visual appearance signals can directly supervise and calibrate underlying continuum mechanics.

## Limitations & Future Work
- **Authors' Admitted Limitations**: The Eulerian background grid in MPM is less naturally aligned with ultra-thin zero-thickness cloth than discrete spring-mass networks, leading to slight tracking errors on planar objects. Severe hand occlusion degrades action extraction, and balancing MPM substeps presents a tradeoff between real-time interactivity (>15 fps) and extreme simulation fidelity.
- **Identified Limitations**: The system assumes continuum conservation and lacks adaptive remeshing or topological cutting for irreversible tearing or severe plastic destruction (beyond manual stiffness scaling to trigger fracture). Furthermore, multi-hand manipulation and dynamic external obstacle collisions are not yet modeled.
- **Future Directions**: Integrating thin-shell elements for fine cloth folds, adding hand trajectory completion models under occlusion, and extending the framework to multi-phase fluid-solid coupling for complex robotic manipulation.

## Related Work & Insights
- **vs. PhysTwin (Jiang et al., 2025)**: PhysTwin uses fixed mass-spring systems with global stiffness fitting. DeformMaster uses a differentiable MPM solver augmented with particle-grid neural residuals and MoCE, significantly improving volumetric and linear rollout while enabling material fracture under scaled stiffness parameters.
- **vs. Spring-Gaus (Zhong et al., 2024)**: Spring-Gaus treats 3D Gaussians directly as physical mass particles, which causes severe visual flying artifacts under large deformations. DeformMaster decouples material particles from appearance Gaussians, ensuring topological robustness.
- **vs. GS-Dynamics (Zhang et al., 2024b)**: GS-Dynamics relies on pure graph neural networks without conservation priors, incurring roughly 3x larger tracking errors during long-horizon rollouts. DeformMaster's hybrid physics-neural formulation offers superior generalization and stability.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegantly integrates particle-grid residuals, distributed compliant actuation, and mixture of constitutive experts into video-driven world models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 20 multi-category real-world sequences, complete ablation studies, and live online playground deployment.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, insightful motivation, and cohesive narrative linking theory with empirical observations.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, interactive paradigm for deformable object simulation, video data synthesis, and embodied robotic manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] NeuIDO: Neural Intrinsic Dynamics Operator for Physics-Informed 4D World Models](https://en.papernotes.org/ECCV2026/robotics/neuido_neural_intrinsic_dynamics_operator_for_physics-informed_4d_world_models/)
- [\[NeurIPS 2026\] JODA: Composable Joint Dynamics for Articulated Objects](https://en.papernotes.org/NeurIPS2026/robotics/joda_composable_joint_dynamics_for_articulated_objects/)
- [\[NeurIPS 2026\] Feedback World Model Enables Precise Guidance of Diffusion Policy](feedback_world_model_enables_precise_guidance_of_diffusion_policy.md)
- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://en.papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)

</div>

<!-- RELATED:END -->
