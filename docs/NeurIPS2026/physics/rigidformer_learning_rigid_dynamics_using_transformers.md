---
title: >-
  [Paper Note] RigidFormer: Learning Rigid Dynamics using Transformers
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Rigid-Body Dynamics] RigidFormer learns mesh-free multi-object rigid dynamics from point clouds using object-level Transformers, Anchor-based RoPE, and differentiable Kabsch alignment, achieving 23.9 FPS and superior long-horizon rollout accuracy.
tags:
  - NeurIPS 2026
  - "Physics & Scientific Computing"
  - Rigid-Body Dynamics
  - Physics Simulation
  - Point Clouds
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/rigidformer_learning_rigid_dynamics_using_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/rigidformer_learning_rigid_dynamics_using_transformers/) for clean math rendering, diagrams, and cross-venue search.

# RigidFormer: Learning Rigid Dynamics using Transformers

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09196](https://arxiv.org/abs/2605.09196)  
**OpenReview**: [https://openreview.net/forum?id=QWRZoUcNGH](https://openreview.net/forum?id=QWRZoUcNGH)  
**Paper**: [https://arxiv.org/abs/2605.09196](https://arxiv.org/abs/2605.09196)  
**Area**: Physics & Scientific Computing  
**Keywords**: rigid-body dynamics, physics simulation, mesh-free point cloud, Transformer, rotary position embedding  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/rigidformer_learning_rigid_dynamics_using_transformers/](https://en.papernotes.org/NeurIPS2026/physics/rigidformer_learning_rigid_dynamics_using_transformers/)  

## TL;DR
Overcoming the computational bottleneck and topology dependencies of mesh- and vertex-based neural simulators, RigidFormer introduces an object-centric mesh-free Transformer simulator that integrates Anchor-based RoPE (ARoPE), Anchor-Vertex Pooling (AVP), and differentiable Kabsch rigid projection, achieving high-fidelity, time-step-controllable multi-rigid contact dynamics from point clouds at real-time speed (23.9 FPS).

## Background & Motivation
Multi-object rigid-body dynamics simulation plays an indispensable role across robotics, computer animation, and embodied AI manipulation. Traditional numerical physics engines (such as PyBullet, MuJoCo, and Isaac Gym) require accurate triangle meshes, calibrated physical parameters, and tuned contact solvers; in real-world perception settings, however, environmental observations often arrive only as imperfect, uncalibrated, and topology-free point clouds. In recent years, graph neural network-based neural simulators (such as MeshGraphNets, FIGNet, and HopNet) have achieved notable progress. Nevertheless, the vast majority of state-of-the-art simulators remain fundamentally tethered to explicit mesh connectivity (faces and edges) and rely on local vertex-level message passing. Such vertex-centric interaction schemes scale quadratically with vertex count ($O(N_V^2)$) and contradict the fundamental physical observation that a rigid body responds to impulses as a coherent whole, leading to prohibitive runtime overhead (often merely 0.2 to 5.7 FPS) and severe autoregressive deformation accumulation during long-horizon rollouts.

To bypass mesh dependence and eliminate the computational bottleneck of vertex-level message passing, researchers confront a fundamental tension: rigid-body motion inherently resides on a low-dimensional 6-DoF manifold and does not require impulse forces to diffuse edge-by-edge across surfaces; yet, collision and contact outcomes are acutely sensitive to fine-grained local surface geometry and spatial extent. Reducing each object to a single center-of-mass or coarse bounding box strips away critical geometric cues necessary for contact resolution. Furthermore, in permutation-invariant multi-object point cloud environments, standard Transformer attention faces structural challenges in balancing object-token permutation equivariance with the injection of 3D metric spatial extent and relative geometry.

This paper's angle of attack is to elevate interaction reasoning to the object level while decoupling global interaction from rigid state advancement via sparse anchors and differentiable manifold projection. **Core idea: shift multi-object interaction reasoning to object-level token self-attention, inject metric spatial extent and relative spatial geometry via Anchor-based Rotary Positional Embedding (ARoPE), advance anchor dynamics at $O((MN_a)^2)$ complexity enriched by Anchor-Vertex Pooling (AVP), and enforce strict rigidity through differentiable Kabsch alignment onto the rigid-body manifold under time-step FiLM conditioning.**

## Method

### Overall Architecture
RigidFormer takes point cloud states from two consecutive physical time steps $\mathbf{x}_{t-1}, \mathbf{x}_t$, nearest-contact displacement vectors, discrete velocity surrogates, and physical properties as inputs to predict the next state $\mathbf{x}_{t+1}$. The overall simulation pipeline comprises four main stages: First, a hierarchical PointNet encoder aggregates each object's point set into a compact object token, collapsing the sequence length of multi-object attention from thousands of vertices to the number of objects $M$. Second, an object-level Transformer decoder models macro-level collision and physical interactions via gated self-attention and time-step FiLM conditioning. Third, a sparse set of farthest point sampled (FPS) anchors query the multi-scale decoder tokens, enriched with local contact geometry via Anchor-Vertex Pooling (AVP) to predict per-anchor accelerations. Finally, Verlet integration advances candidate anchor states, and differentiable Kabsch alignment solves for the optimal $SE(3)$ rigid transform, which is broadcast back to update all full-resolution vertices.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: two-frame point states, physics params & FiLM step code"] --> Enc["Hierarchical PointNet Encoder<br/>Multi-scale geometry pooled to object tokens"]
    Enc --> KD1["Object-Level Interaction & Time-Step Conditioning<br/>Object self-attention with gate attenuator and FiLM modulation"]
    KD1 --> KD2["Anchor-based Rotary Positional Embedding ARoPE<br/>Phase encoding over FPS anchors with mean-pooling"]
    KD2 --> KD3["Anchor State Advance & Anchor-Vertex Pooling AVP<br/>Isotropic kernel pools contact features; cross-attention predicts accel"]
    KD3 --> Verlet["Verlet Integration to candidate anchor coordinates"]
    Verlet --> KD4["Differentiable Kabsch Rigid Manifold Projection<br/>Closed-form SVD solves optimal SE(3) transform and broadcasts"]
    KD4 --> Out["Output: next-step full-resolution point cloud state"]
```

### Key Designs

**1. Object-Level Interaction & Time-Step Conditioning: shrinking sequence cost and adapting temporal scales**
Prior graph-based physics simulators typically build mesh-graph networks over thousands of surface vertices, incurring $O(N_V^2)$ computational complexity. Leveraging the fact that a rigid body responds as an integral entity, RigidFormer encodes each object $i$ with $N_v^{(i)}$ points into a single $D=768$ object token $\mathbf{o}_t^{(i)}$ via a shared hierarchical PointNet. Input vertex features comprise nearest contact displacement $\mathbf{d}_t^{(i)}$, discrete velocity $\mathbf{v}_t^{(i)} = \mathbf{x}_t^{(i)} - \mathbf{x}_{t-1}^{(i)}$, reference offset $\mathbf{r}_t^{(i)} = \mathbf{x}_t^{(i)} - \mathbf{x}_{\text{ref}}^{(i)}$, and physical parameters $\boldsymbol{\phi}^{(i)} = [m, \mu, \epsilon]$ (mass, friction, restitution). In the 4-layer Transformer decoder, 16 learned unpositioned register tokens are appended, and each self-attention block is modulated by an element-wise Sigmoid gate $\mathbf{y} = \sigma(\mathbf{G}(\mathbf{Q})) \odot \text{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ to dynamically attenuate weak or noisy interaction reads. Additionally, to support variable integration step sizes $\Delta t$, each layer incorporates FiLM conditioning:
$$
\hat{\mathbf{Z}}_t^{(\ell)} = \boldsymbol{\gamma}_\ell(\mathbf{c}) \odot \tilde{\mathbf{Z}}_t^{(\ell)} + \boldsymbol{\beta}_\ell(\mathbf{c})
$$
where $\mathbf{c} = (s, s^2) \in \mathbb{R}^2$ with $s \propto \Delta t$ captures first-order temporal scaling and $s^2$ reflects the $\Delta t^2$ factor in Verlet integration, allowing a single trained model to operate across diverse temporal discretizations.

**2. Anchor-based Rotary Positional Embedding (ARoPE): balancing spatial extent awareness with permutation equivariance**
In multi-object dynamics, the object sequence possesses no inherent ordering; the network must remain strictly permutation-equivariant with respect to object tokens, while contact dynamics inherently depend on world-frame metric geometry, orientation, and shape extent. Encoding each object merely via its centroid discards shape cues and leads to collision penetrations; conversely, encoding all vertices incurs prohibitive computational cost and impairs generalization. RigidFormer introduces Anchor-based Rotary Positional Embedding (ARoPE). For each object's $N_a=4$ FPS anchors $\{\mathbf{x}_k^{(i)}\}_{k=1}^{N_a}$, a shared 3D rotary mapping $\psi_\omega(\cdot)$ maps each coordinate to a 96-D multi-frequency phase descriptor, followed by mean-pooling aggregation across anchors:
$$
\text{ARoPE}(\{\mathbf{x}_k^{(i)}\}) = \frac{1}{N_a} \sum_{k=1}^{N_a} \bigoplus_{j=1}^3 \left[\{\omega_l x_{k,j}^{(i)}\}_{l=1}^{d_c/2}; \{\omega_l x_{k,j}^{(i)}\}_{l=1}^{d_c/2}\right]
$$
This pooled descriptor provides the rotation angles for queries and keys $\mathbf{q}, \mathbf{k}$ in attention. By virtue of the symmetric mean operator, ARoPE is strictly invariant to anchor reindexing, preserves object-token permutation equivariance, and injects metric 3D extent and relative spatial geometry into cross-object and anchor attention.

**3. Anchor State Advance & Anchor-Vertex Pooling (AVP): coupling contact-local geometry with $O((MN_a)^2)$ updates**
Although rigid motion is low-dimensional (6-DoF), contact accelerations during collision depend critically on local surface geometry near contact sites. Directly regressing rotations and translations suffers from $SO(3)$ parameterization discontinuities, while dense vertex attention is computationally unfeasible. RigidFormer selects $N_a=4$ anchors per object to advance dynamic states. To inject fine-grained contact geometry into anchors without paying full vertex attention costs, Anchor-Vertex Pooling (AVP) aggregates encoder vertex features around each anchor via a learnable isotropic Gaussian distance kernel:
$$
\mathbf{u}_t^{(i,k)} = \frac{\sum_{v=1}^{N_v^{(i)}} w_t^{(i,k,v)} \mathbf{f}_t^{(i,v)}}{\sum_{v=1}^{N_v^{(i)}} w_t^{(i,k,v)}}, \quad w_t^{(i,k,v)} = \exp\left(-\frac{\|\mathbf{x}_t^{(i,v)} - \mathbf{q}_t^{(i,k)}\|}{\sigma}\right)
$$
AVP is inherently invariant to vertex permutations and invariant under rigid transformations of point and anchor coordinates. The resulting 256-D feature is concatenated with anchor queries to attend across multi-scale decoder tokens (layers 0, 1, 2, 4) in parallel cross-attention, predicting per-anchor accelerations $\mathbf{a}_t^{(i,k)}$. Candidate anchor positions are then advanced via Verlet integration: $\hat{\mathbf{q}}_{t+1}^{(i,k)} = \mathbf{a}_t^{(i,k)} \Delta t^2 + 2\mathbf{q}_t^{(i,k)} - \mathbf{q}_{t-1}^{(i,k)}$.

**4. Differentiable Kabsch Rigid Manifold Projection: enforcing geometric rigidity to eliminate rollout drift**
Unconstrained neural network predictions on candidate anchors inevitably introduce small non-rigid distortions that accumulate catastrophically across autoregressive rollouts. RigidFormer incorporates a differentiable Kabsch algorithm to align reference anchors $\mathbf{q}_{\text{ref}}^{(i,k)}$ to candidate anchors $\hat{\mathbf{q}}_{t+1}^{(i,k)}$. Through singular value decomposition (SVD) of the centered cross-covariance matrix, it solves analytically for the optimal rotation matrix $\mathbf{R}^{(i)} \in SO(3)$ and translation vector $\mathbf{t}^{(i)}$:
$$
\mathbf{H} = \sum_{k} (\mathbf{q}_{\text{ref}}^{(i,k)} - \bar{\mathbf{q}}_{\text{ref}}^{(i)}) (\hat{\mathbf{q}}_{t+1}^{(i,k)} - \bar{\hat{\mathbf{q}}}^{(i)})^\top, \quad \mathbf{U}, \mathbf{\Sigma}, \mathbf{V}^\top = \operatorname{SVD}(\mathbf{H})
$$
$$
\mathbf{R}^{(i)} = \mathbf{V} \operatorname{diag}(1, 1, \det(\mathbf{V}\mathbf{U}^\top)) \mathbf{U}^\top, \quad \mathbf{t}^{(i)} = \bar{\hat{\mathbf{q}}}^{(i)} - \mathbf{R}^{(i)} \bar{\mathbf{q}}_{\text{ref}}^{(i)}
$$
Implemented with the RoMa library for stable differentiation near singular value degeneracies, the computed transform is broadcast to all full-resolution vertices: $\mathbf{x}_{t+1}^{(i,v)} = \mathbf{R}^{(i)} \mathbf{x}_{\text{ref}}^{(i,v)} + \mathbf{t}^{(i)}$. This closed-form projection guarantees exact preservation of intra-object pairwise distances by construction, completely preventing non-rigid deformation during long-horizon rollouts.

### Loss & Training
The overall training objective combines Smooth L1 losses over positions and accelerations, evaluated before and after Kabsch rigid alignment at anchor locations:
$$
\mathcal{L} = \lambda_{\text{pos}} \left(\mathcal{L}_{\text{pos}}^{\text{raw}} + \mathcal{L}_{\text{pos}}^{\text{rigid}}\right) + \lambda_{\text{acc}} \left(\mathcal{L}_{\text{acc}}^{\text{raw}} + \mathcal{L}_{\text{acc}}^{\text{rigid}}\right)
$$
with weights set to $\lambda_{\text{pos}} = 10, \lambda_{\text{acc}} = 1$. Ground-truth accelerations are computed using the discrete Verlet formula $\mathbf{a}_t^{\text{gt}} = (\mathbf{q}_{t+1}^{\text{gt}} - 2\mathbf{q}_t^{\text{gt}} + \mathbf{q}_{t-1}^{\text{gt}}) / \Delta t^2$. The model is trained for 300 epochs on NVIDIA A100 GPUs using AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay 0.01) with a base learning rate of $10^{-4}$, 10-epoch linear warmup, cosine learning rate decay to $10^{-6}$, and gradient norm clipping at 1.0. Training data is augmented with random Z-axis scene rotations (sampled in $5^\circ$ increments) and random object order permutations.

## Key Experimental Results

### Main Results
Evaluated on the standard Multi-Object Video (MOVi) benchmarks (MOVi-A, MOVi-B, MOVi-Sphere) across 50, 75, and 100 autoregressive rollout steps. Performance is measured using Translation RMSE (Pos, in meters) and Orientation RMSE (Ori, in degrees via quaternion geodesic distance).

| Model | Input Modality | MOVi-A (50 / 75 / 100 frames) | MOVi-B (50 / 75 / 100 frames) | MOVi-Sphere (50 / 75 / 100 frames) |
|---|---|---|---|---|
| MGN | Mesh | 0.705 / N/A / N/A | 0.538 / N/A / N/A | N/A / N/A / N/A |
| FIGNet | Mesh | 0.132 / 0.285 / 0.492 (Pos)<br/>7.10 / 14.62 / 23.30 (Ori) | 0.141 / 0.300 / 0.516 (Pos)<br/>7.39 / 15.16 / 24.96 (Ori) | N/A / N/A / N/A |
| HCMT | Mesh | 0.239 / 0.538 / 0.951 (Pos)<br/>5.70 / 11.82 / 18.40 (Ori) | 0.237 / 0.527 / 0.932 (Pos)<br/>4.72 / 9.80 / 17.43 (Ori) | 0.243 / 0.541 / 0.956 (Pos)<br/>4.19 / 8.21 / 13.81 (Ori) |
| VPD | Point | 0.235 / 0.489 / 0.827 (Pos)<br/>5.10 / 11.66 / 20.37 (Ori) | 0.275 / 0.581 / 0.987 (Pos)<br/>4.65 / 9.70 / 16.99 (Ori) | 0.244 / 0.510 / 0.855 (Pos)<br/>4.47 / 9.50 / 17.65 (Ori) |
| HopNet | Mesh | 0.054 / 0.115 / 0.196 (Pos)<br/>5.64 / 11.84 / 18.83 (Ori) | 0.047 / 0.101 / 0.176 (Pos)<br/>4.91 / 10.35 / 17.91 (Ori) | 0.034 / 0.073 / 0.124 (Pos)<br/>4.05 / 8.21 / 13.68 (Ori) |
| **RigidFormer (Ours, $\Delta t=1$)** | Point | **0.049 / 0.103 / 0.177** (Pos)<br/>**5.06 / 10.90 / 18.32** (Ori) | **0.050 / 0.095 / 0.161** (Pos)<br/>**3.97 / 8.51 / 15.33** (Ori) | **0.026 / 0.057 / 0.099** (Pos)<br/>**3.00 / 6.48 / 11.19** (Ori) |
| **RigidFormer (Ours, $\Delta t=10$)** | Point | **0.018 / 0.068 / 0.118** (Pos)<br/>**1.47 / 6.98 / 11.93** (Ori) | **0.029 / 0.069 / 0.115** (Pos)<br/>**1.51 / 5.89 / 10.85** (Ori) | **0.014 / 0.045 / 0.076** (Pos)<br/>**1.09 / 4.30 / 7.47** (Ori) |

### Ablation Study
On the geometrically diverse MOVi-B dataset, ablations examine positional embedding schemes, gated attention, and differentiable Kabsch alignment under the $\Delta t=1$ baseline:

| Configuration / Variant | 50-step Pos (m) | 75-step Pos (m) | 100-step Pos (m) | 50-step Ori ($^\circ$) | 75-step Ori ($^\circ$) | 100-step Ori ($^\circ$) | Note |
|---|---|---|---|---|---|---|---|
| **Full Model (ARoPE + Gated + Diff Kabsch)** | **0.050** | **0.095** | **0.161** | **3.97** | **8.51** | **15.33** | Default configuration |
| w/o Gated Attention | 0.077 | 0.153 | 0.259 | 4.70 | 9.98 | 17.12 | Position error surges +60.9% |
| w/o Differentiable Kabsch Alignment | 0.052 | 0.098 | 0.169 | 4.08 | 8.79 | 15.79 | Lacks manifold projection gradient |
| PE: Sinusoidal | 0.051 | 0.100 | 0.172 | 4.10 | 8.68 | 15.30 | Lacks metric 3D extent |
| PE: Learned | 0.054 | 0.103 | 0.176 | 4.24 | 9.01 | 15.94 | Breaks permutation equivariance |
| PE: OBB | 0.060 | 0.114 | 0.189 | 4.38 | 9.44 | 16.83 | Coarse geometric bounds |
| PE: PCA | 0.380 | 0.867 | 1.548 | 7.02 | 15.11 | 25.79 | Severe sign & axis flip ambiguities |
| PE: SE(3) | 0.052 | 0.099 | 0.167 | 4.25 | 9.21 | 16.36 | Missing sparse anchor geometry |

### Key Findings
- **Mesh-free representation outperforms mesh-based baselines**: Operating purely on unorganized point clouds, RigidFormer achieves a 100-frame position/orientation error of $0.161\,\text{m}/15.33^\circ$ on MOVi-B at $\Delta t=1$, outperforming the strongest mesh baseline HopNet ($0.176\,\text{m}/17.91^\circ$). With temporal step conditioning ($\Delta t=10$), autoregressive accumulation steps drop by $10\times$, cutting 100-frame errors to $0.115\,\text{m}/10.85^\circ$.
- **Gated attention and differentiable alignment are critical for long horizons**: Removing sigmoid gated attention degrades 100-step position error from 0.161 m to 0.259 m, demonstrating that suppressing irrelevant inter-object attention is essential for stable rollouts; differentiable Kabsch alignment ensures exact rigidity and supplies stabilizing gradient flows that curb translational drift.
- **Superior efficiency and massive scene scaling**: Benchmarked on an RTX 5080, RigidFormer runs at 23.9 FPS (an $8\times$ speedup over FIGNet at 3.0 FPS, and $101\times$ over HopNet at 0.2 FPS). In the WreckingBall benchmark with 216 colliding cubes, it maintains 20 FPS and robust stability, and generalizes successfully to direction-commanded articulated characters (ASE Humanoid and Unitree G1 robot).

## Highlights & Insights
- **Dual-level decoupling of object tokens and sparse anchors**: Whole-scene macro-interactions are processed compactly at the object-token level, while micro-contact physics and geometric updates are handled by only $N_a=4$ anchors, reconciling high-resolution contact fidelity with low interaction complexity.
- **Symmetric inductive biases ensuring geometric generalization**: ARoPE achieves anchor reindexing invariance through symmetric mean pooling, while AVP achieves vertex reindexing invariance via normalized isotropic kernel weights, preserving strict object permutation equivariance across diverse point counts and unseen shapes.
- **Closed-form manifold projection as a physical safeguard**: Rather than hoping an unconstrained network learns rigid body preservation over hundreds of autoregressive steps, RigidFormer incorporates closed-form SVD Kabsch alignment into the final stage, merging deep learning flexibility with rigorous physical invariants.

## Limitations & Future Work
- **Reliance on instance segmentation labels**: The current pipeline requires object segmentation IDs to group points into object tokens; noisy segmentation or oversegmentation in real perception pipelines may degrade token encoding.
- **Severe occlusion and extreme point sparsity**: Although robust to 25% random point masking, under severe occlusions where objects lose essential geometric structure, sparse anchors struggle to capture shape extents, risking inter-object interpenetration.
- **Extension to mixed rigid-deformable systems**: The current architecture focuses on rigid objects; integrating anchor dynamics with local deformation fields to simulate interacting rigid, cloth, and fluid bodies presents a promising future avenue.

## Related Work & Insights
- **vs MeshGraphNets / FIGNet / HopNet**: Traditional neural simulators depend strictly on surface mesh connectivity and perform expensive vertex/face message passing ($O(N_V^2)$), running slowly (0.2~5.7 FPS) and accumulating non-rigid deformation; RigidFormer eliminates mesh requirements, reasoning at the object-anchor level for real-time simulation (23.9 FPS) with zero deformation drift.
- **vs SDF-Sim**: While SDF-Sim avoids explicit mesh connectivity through learned implicit distance fields, it requires hours of offline pre-training to fit SDF representations; RigidFormer operates directly on raw point clouds with zero offline pre-processing and initiates rollouts from just 2 warmup frames.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Elegant synthesis of object-level Transformers, sparse anchors, ARoPE, and closed-form differentiable rigid projection]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 3 MOVi benchmarks, cross-dataset transfer, resolution generalizability, 200+ object collisions, and articulated body extensions]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formal definitions, clear theoretical symmetry guarantees, and thorough ablation analyses]
- Value: ⭐⭐⭐⭐⭐ [Establishes a powerful, scalable bridge from 3D vision perception directly into high-fidelity neural physics simulation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Predictive Geometry of Hidden Trajectories in Transformers](https://en.papernotes.org/NeurIPS2026/interpretability/predictive_geometry_of_hidden_trajectories_in_transformers/)
- [\[NeurIPS 2026\] Transformers Linearly Represent Highly Structured World Models](https://en.papernotes.org/NeurIPS2026/others/transformers_linearly_represent_highly_structured_world_models/)
- [\[NeurIPS 2026\] Wasserstein Residuals: Learning Gradient Flows from Population Dynamics](https://en.papernotes.org/NeurIPS2026/learning_theory/wasserstein_residuals_learning_gradient_flows_from_population_dynamics/)
- [\[ICLR 2026\] Neural Dynamics Self-Attention for Spiking Transformers](../../ICLR2026/others/neural_dynamics_self-attention_for_spiking_transformers.md)
- [\[NeurIPS 2026\] Soft Geometric Inductive Bias for Object Centric Dynamics](https://en.papernotes.org/NeurIPS2026/others/soft_geometric_inductive_bias_for_object_centric_dynamics/)

</div>

<!-- RELATED:END -->
