---
title: >-
  [Paper Note] GeoTransolver: Learning Physics on Irregular Domains using Multi-scale Geometry Aware Physics Attention Transformer
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][neural operator] To address geometry dilution across depth, boundary-layer to far-field scale mismatch, and single-shot regime conditioning in industrial CAE, GeoTransolver equips Transolver with Geometry-Aware Latent Embeddings (GALE) and multi-scale context projectors, cutting flow and structural crash errors across massive irregular domains.
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "neural operator"
  - "geometry-aware attention"
  - "multi-scale ball query"
  - "industrial CAE surrogate"
  - "persistent regime conditioning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a/) for clean math rendering, diagrams, and cross-venue search.

# GeoTransolver: Learning Physics on Irregular Domains using Multi-scale Geometry Aware Physics Attention Transformer

**Conference**: NeurIPS 2026  
**arXiv**: [2512.20399](https://arxiv.org/abs/2512.20399)  
**Code**: [https://github.com/NVIDIA/physicsnemo-cfd](https://github.com/NVIDIA/physicsnemo-cfd)  
**Area**: Physics-Driven Simulation  
**Keywords**: neural operator, geometry-aware attention, multi-scale ball query, industrial CAE surrogate, persistent regime conditioning  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a/](https://en.papernotes.org/NeurIPS2026/physics/geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a/)  

## TL;DR
To address geometry dilution across depth, boundary-layer to far-field scale mismatch, and single-shot regime conditioning in industrial CAE, GeoTransolver equips Transolver with Geometry-Aware Latent Embeddings (GALE) and multi-scale context projectors, cutting flow and structural crash errors across massive irregular domains.

## Background & Motivation
Computer-Aided Engineering (CAE) workflows increasingly rely on deep learning surrogates to accelerate aerodynamic analysis and nonlinear structural simulations, cutting down the massive computational costs of high-fidelity CFD and FEA solvers. In recent years, neural operators and transformer-based architectures have emerged as promising tools for modeling complex physical fields over irregular meshes. However, deploying these deep learning models onto industrial-scale meshes exposes three pervasive failure modes that fundamentally impair their predictive accuracy and physical fidelity.

The first failure mode is geometry dilution across network depth. Industrial simulation meshes routinely contain tens to hundreds of millions of elements, with localized, non-uniform refinements concentrated around boundary layers, separation bubbles, and wake regions. Conventional transformer-based operators inject geometry embeddings exclusively at the input layer; as representations traverse successive attention layers, high-frequency boundary details are progressively blurred, leaving deeper layers unable to recall fine-grained geometric features precisely where wall-shear stress and separation physics matter most. The second failure mode is scale mismatch on non-uniform discretizations: mesh element sizes often vary across three orders of magnitude between boundary layers and the far field, rendering single-radius spatial queries ineffective. The third failure mode is single-shot regime conditioning, where operating parameters (such as Mach number or angle of attack) are concatenated once at the input, causing representations to drift away from the specified operating state in deeper layers.

While prior approaches such as Domino and AB-UPT introduce geometry primarily at the input, and GAOT incorporates geometry only at encoder/decoder boundaries, intermediate processing layers remain deprived of direct geometric grounding. **The core idea is to employ multi-scale ball queries to capture multi-resolution geometric features across boundary-layer and far-field scales, and project surface geometry alongside operating parameters into a unified slice-token basis that is persistently recalled via cross-attention at every GALE layer.**

## Method

### Overall Architecture
GeoTransolver operates on three distinct input streams: a set of physical query points with initial coordinates and features $X = \{(\mathbf{x}_i, \mathbf{f}_i)\}_{i=1}^N$, a surface boundary mesh point cloud $\mathcal{G} = \{\mathbf{g}_j\}_{j=1}^M$, and global scalar operating regime parameters $\mathbf{p} \in \mathbb{R}^{d_p}$ (e.g., free-stream Mach number, Reynolds number, or impact velocity). The workflow comprises an upfront context extraction stage executed once per forward pass, followed by an iterative physical field evolution backbone built from stacked GALE blocks.

During context construction, multi-scale geometric processors extract bidirectional spatial features between the query points and the surface mesh. A non-decoding context projector $\mathcal{T}$ maps the surface geometry, the global operating parameters, and the multi-scale geometric tokens into a unified latent slice-token space with identical slice count $S$ and attention head count $H$. These slice tokens are concatenated into a persistent shared context tensor $C$. Concurrently, local multi-scale features are concatenated directly onto the initial input tokens. In the main backbone, physical state tokens undergo physics-aware self-attention across learned slices, cross-attend to the persistent context tensor $C$, blend the resulting representations via a learnable per-layer gate, and project back to physical point space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Inputs: Query points X, Geometry mesh G, Global parameters p"] --> Prep["Geometric Preprocessing & Multi-scale Feature Extraction"]
    Prep --> Proj["Context Projector: Construct Slice Context C<br/>[Z_geo, Z_glob, Z_1, ..., Z_Ns]"]
    Prep --> Aug["Local Feature Augmentation: x_tilde_i"]
    Aug --> Block["Stacked GALE Blocks: Forward State Evolution"]
    Proj -.->|"Persistent Cross-Attention at Every Layer"| Block
    subgraph GALE ["Inside GALE Block"]
        direction TB
        B1["Physics State Slice Projection & Self-Attention"] --> B2["Learnable Gated Fusion: Self- & Cross-Attention"]
        B3["Cross-Attention: Queries from State, Keys/Values from Context C"] --> B2
        B2 --> B4["Slice De-projection to Physical Points"]
    end
    Block --> Out["Output: Predicted Physical Fields (Velocity, Pressure, Shear, Displacement)"]
```

### Key Designs

**1. GALE Cross-Attention: Preventing Geometry Dilution Across Depth**

Standard Transolver maps $N$ input points onto $S$ learned slice tokens to perform physics self-attention at linear complexity, but deeper layers lose contact with boundary geometry because each layer only processes the hidden states of its predecessor. GALE overcomes this limitation by inserting a cross-attention step immediately after state self-attention in every transformer layer. The active layer's physical slice tokens serve as queries, while the precomputed shared geometry and global context $C$ provides the keys and values. To allow the model to autonomously balance internal state dynamics and geometric boundary constraints across depth, the two attention streams are combined using a layer-specific learnable gate $\alpha = \sigma(\eta)$:
$$\tilde{\mathbf{Z}} = (1 - \alpha) \mathbf{Z}_{\text{self}} + \alpha \mathbf{Z}_{\text{cross}}$$
where $\eta$ is a learnable scalar parameter and $\sigma$ denotes the sigmoid function. This persistent cross-attention guarantees that near-wall gradients and boundary-layer separation mechanics remain grounded in boundary geometry even in the deepest processing layers.

**2. Multi-Scale Geometric Processors: Bridging Boundary-Layer to Far-Field Discretization Mismatches**

Industrial aerodynamic grids exhibit cell size disparities exceeding 1000:1 between near-wall boundary layers and far-field boundaries. A single neighborhood radius either oversamples local boundary points or fails to capture non-local flow structures. GeoTransolver introduces geometric processors $\Pi_{r_s, k_s}$ across $N_s$ discrete scales $\{(r_s, k_s)\}_{s=1}^{N_s}$ spanning radii from fine near-wall distances (e.g., $0.01$) to broad domains (e.g., $5.0$). These processors operate along two symmetric paths: an Input-to-Geometry path where nearby query points are aggregated around surface mesh points to produce scale-specific context slices $\mathbf{Z}_s = \mathcal{T}_s(\mathbf{h}_s^{\text{ctx}})$, and a Geometry-to-Input path where surface points are gathered around each query point to construct local boundary augmentation vectors $\mathbf{u}_i = [\mathbf{h}_1^{\text{loc}}, \dots, \mathbf{h}_{N_s}^{\text{loc}}]$. This dual aggregation structure simultaneously resolves steep normal boundary gradients and large-scale wake interactions.

**3. Persistent Regime Projectors and Backend-Agnostic Attention: Preventing Regime Drift with Modular Flexibility**

To eliminate representation drift caused by single-shot parameter concatenation at the input, GeoTransolver incorporates dedicated half-attention context projectors $\mathcal{T}_{\text{glob}}$ and $\mathcal{T}_{\text{geo}}$. Given arbitrary token sequences, the projector generates queries $\mathbf{Q}$ and keys $\mathbf{K}$, computes slice logits via projection matrix $W_s \in \mathbb{R}^{D \times S}$, and computes normalized slice assignments $\mathbf{A} = \text{softmax}_S(\mathbf{Q} W_s / \tau)$ to produce slice tokens $\mathbf{Z} = \overline{\mathbf{A}}^\top \mathbf{K} \in \mathbb{R}^{H \times S \times D}$. By mapping scalar operating parameters and boundary geometry directly into the latent slice basis, operating conditions persistently constrain the physical state across all layers. Furthermore, because geometric conditioning enters exclusively through a decoupled cross-attention branch, the internal self-attention backend is fully modular; in transient nonlinear crash dynamics, replacing physics self-attention with FLARE attention yields improved accuracy and computational efficiency while retaining the identical geometric context pathway.

### Loss & Training
The network is optimized end-to-end against high-fidelity ground truth simulation fields using relative $L_1$ norm supervision:
$$\mathcal{L} = \frac{\sum_{j} \|u_j - \tilde{u}_j\|}{\sum_{j} \|u_j\|}$$
For multi-field aerodynamic problems encompassing surface pressure $p_s$, wall-shear stress $\tau_w$, volume pressure $p_v$, and velocity $\mathbf{u}$, the loss is computed as a weighted sum over target fields. Training is conducted with the Muon optimizer on NVIDIA GB200 and H100 clusters using bfloat16 mixed precision and `torch.compile` acceleration, scaling up to 500 epochs.

## Quantitative Results

### Main Benchmarks
The architecture was evaluated across three large-scale industrial aerodynamics benchmarks (DrivAerML, Luminary SHIFT-SUV, Luminary SHIFT-Wing) and two nonlinear crash dynamics datasets (bumper beam impact and Body-in-White frontal crash).

The table below reports relative $L_1$ errors (%) on volume flow fields across SHIFT-SUV (Estate and Fastback body styles) and SHIFT-Wing (transonic regimes at Mach 0.5 and 0.85):

| Dataset / Regime | Model | Volume Pressure $p_v$ Rel $L_1$ (%) | Velocity $u$ Rel $L_1$ (%) | Drag $C_D$ ($R^2$) | Lift $C_L$ ($R^2$) |
|---|---|---|---|---|---|
| SHIFT-SUV Estate | **GeoTransolver** | **0.0026** | **1.36** | **0.98** | **0.88** |
| SHIFT-SUV Estate | AB-UPT | 0.0025 | 2.25 | - | - |
| SHIFT-SUV Estate | Transolver | 0.0040 | 1.87 | - | - |
| SHIFT-SUV Estate | DoMINO | 0.0062 | 8.14 | - | - |
| SHIFT-SUV Fastback | **GeoTransolver** | **0.0023** | **1.30** | **0.99** | **0.99** |
| SHIFT-SUV Fastback | AB-UPT | 0.0024 | 2.21 | - | - |
| SHIFT-SUV Fastback | Transolver | 0.0039 | 1.81 | - | - |
| SHIFT-SUV Fastback | DoMINO | 0.0067 | 7.73 | - | - |
| SHIFT-Wing Ma=0.5 | **GeoTransolver** | **0.022** | **1.92** | **1.00** | **1.00** |
| SHIFT-Wing Ma=0.5 | AB-UPT | 0.027 | 9.56 | 1.00 | 1.00 |
| SHIFT-Wing Ma=0.5 | Transolver | 1.19 | 3.60 | 1.00 | 1.00 |
| SHIFT-Wing Ma=0.5 | DoMINO | 2.25 | 21.34 | 1.00 | 1.00 |
| SHIFT-Wing Ma=0.85 | **GeoTransolver** | **0.099** | **2.00** | **1.00** | **1.00** |
| SHIFT-Wing Ma=0.85 | AB-UPT | 0.125 | 9.51 | 1.00 | 1.00 |
| SHIFT-Wing Ma=0.85 | Transolver | 1.34 | 3.72 | 1.00 | 1.00 |
| SHIFT-Wing Ma=0.85 | DoMINO | 3.17 | 29.20 | 1.00 | 1.00 |

On nonlinear structural crash dynamics, relative spatiotemporal $L_2$ errors on bumper beam and full BIW impact are summarized below:

| Model | Bumper Beam $\epsilon_{L_2}$ | BIW Crash $\epsilon_{L_2}$ | Training Speed (s/epoch) | Parameters |
|---|---|---|---|---|
| Transolver | $9.12 \times 10^{-3}$ | $1.60 \times 10^{-2}$ | 4.8 | 3.70M |
| GeoTransolver | $7.32 \times 10^{-3}$ | $1.33 \times 10^{-2}$ | 7.5 | 5.69M |
| **GeoTransolver (FLARE)** | $\mathbf{6.80 \times 10^{-3}}$ | $\mathbf{8.95 \times 10^{-3}}$ | 7.1 | 5.15M |

### Ablation Studies
On the DrivAerML test set (48 car geometries, including 20% out-of-distribution drag designs), ablations evaluated GALE depth, multi-scale ball-query radii, and ball-query neighborhood size $k$:

| Axis | Configuration | Parameters | Surface $p_s$ (%) | Wall Shear $\tau_w$ (%) | Drag $C_D$ ($R^2$) | Lift $C_L$ ($R^2$) | Volume $p_v$ (%) | Velocity $u$ (%) |
|---|---|---|---|---|---|---|---|---|
| Depth | 6 Layers | 9M | 3.52 | 5.88 | 0.996 | 0.987 | 3.79 | 4.44 |
| Depth | 10 Layers | 14M | 3.25 | 5.51 | 0.995 | 0.987 | 3.31 | 4.21 |
| Depth | 14 Layers | 20M | 3.11 | 5.29 | 0.995 | 0.983 | 3.34 | 4.24 |
| Depth | 18 Layers | 26M | 2.95 | 5.19 | 0.994 | 0.987 | 3.08 | 4.08 |
| **Full Model** | **20 Layers, 6 Radii, $k=32$** | **29M** | **2.86** | **4.90** | **0.996** | **0.991** | **3.09** | **4.02** |
| Radii | 1 Scale ($r=0.05$) | 12M | 3.14 | 5.38 | 0.993 | 0.989 | 3.60 | 4.34 |
| Radii | 1 Scale ($r=2.5$) | 12M | 3.09 | 5.38 | 0.995 | 0.986 | 3.24 | 4.20 |
| Radii | 4 Scales ($0.05 \sim 2.5$) | 21M | 3.03 | 5.23 | 0.993 | 0.989 | 3.06 | 4.06 |
| Kernel | $k=8$ | 13M | 3.12 | 5.32 | 0.994 | 0.984 | 3.37 | 4.06 |
| Kernel | $k=16$ | 18M | 3.07 | 5.27 | 0.993 | 0.989 | 3.12 | 4.11 |

### Key Findings
- **Multi-scale geometric coverage is non-negotiable**: Single-scale radii reach a performance plateau of 5.38% relative error on wall-shear stress $\tau_w$, whereas the 6-scale configuration spanning $r=0.01$ to $5.0$ reduces error to 4.90%, confirming that capturing boundary-layer gradients alongside macroscopic wake dynamics requires multi-scale neighborhoods.
- **Sensitivity to geometry token density**: Varying geometry points from 50k to 300k at 20k query points decreases volume pressure error dramatically from 11.1% to 3.09%, illustrating that adequate geometric resolution is foundational for outer-flow field reconstruction.
- **Modularity of attention backend**: In the Body-in-White crash experiment, swapping physics self-attention for FLARE attention lowered parameters from 5.69M to 5.15M and improved training throughput from 7.5 s/epoch to 7.1 s/epoch, while reducing crash error from $1.33 \times 10^{-2}$ to $8.95 \times 10^{-3}$.

## Strengths & Insights
- Persistent Slice-Basis Geometry Conditioning: Projecting unstructured geometry point clouds, operating parameters, and multi-scale ball-query tokens into a shared slice basis allows deep transformer layers to continuously ground their state representations via cross-attention without inflating memory footprint.
- Dual-Path Geometric Processors: Decomposing spatial queries into an input-to-geometry context pathway and a geometry-to-input local augmentation pathway preserves both global flow alignment and sharp near-wall gradients.
- Production-Grade Industrial Integration: Implemented natively in NVIDIA PhysicsNeMo with Muon optimization and GPU kernel compilation, the model demonstrates practical scalability on industrial meshes containing over 140 million cells.

## Limitations & Future Work
- **Computational and memory overhead**: Multi-scale ball queries introduce local neighbor search overhead, resulting in roughly a $2\times$ training and inference latency increase relative to unaugmented baselines, and requiring query token downsampling (from 200k to 160k) on 80 GB GPUs under the 6-scale setup.
- **Extrapolation under extreme shape variations**: On out-of-distribution DrivAerML designs possessing extreme high or low drag values, predictions exhibit minor oscillations around turning points, suggesting that extreme geometries require specialized data augmentation strategies.
- **Scope of transient contact mechanics**: The crash dynamics evaluation is restricted to short horizons (120 ms across 25 time steps) on a single frontal barrier impact setup; extending geometric persistence to multi-body contact separation across longer durations remains an open research direction.

## Related Work & Comparison
- **vs Transolver**: Transolver introduces slice-based physics attention to achieve linear complexity, but confines geometry injection to the input layer, leading to severe geometry dilution at depth. GeoTransolver introduces GALE cross-attention to maintain persistent geometric recall throughout all layers.
- **vs GAOT**: GAOT applies multiscale graph neural operators at the encoder and decoder boundaries, leaving internal transformer processor layers without direct geometric recall. GeoTransolver projects geometry into the same slice basis as physical states and cross-attends at every layer.
- **vs Domino / AB-UPT**: Domino and AB-UPT employ multi-scale ball queries or geometry tokens at the input level, but lack depth-persistent cross-attention conditioning. GeoTransolver unifies multi-scale ball queries with per-layer slice cross-attention.

## Ratings
- Novelty: ⭐⭐⭐⭐☆ (Addresses three concrete industrial CAE bottlenecks through GALE attention and unified slice context projection)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Extensive validation across three external aerodynamics benchmarks, two structural crash datasets, and comprehensive ablations)
- Writing Quality: ⭐⭐⭐⭐⭐ (Crisp problem formulation, direct mapping between failure modes and architectural solutions, and meticulous mathematical specification)
- Practical Impact: ⭐⭐⭐⭐⭐ (Open-sourced in NVIDIA PhysicsNeMo, demonstrating superior surrogate accuracy across 140M-cell industrial geometries)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Geometry Meets Physics: Data-Efficient Pre-Training for Unstructured Neural PDE Solvers](https://en.papernotes.org/NeurIPS2026/physics/geometry_meets_physics_data_efficient_pre_training_for_unstructured_neural_pde_s/)
- [\[NeurIPS 2026\] Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning](https://en.papernotes.org/NeurIPS2026/physics/geometry_aware_post_hoc_uncertainty_quantification_in_operator_learning/)
- [\[AAAI 2026\] PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics](../../AAAI2026/physics/pimrl_physics-informed_multi-scale_recurrent_learning_for_burst-sampled_spatiote.md)
- [\[AAAI 2026\] Towards a Foundation Model for Partial Differential Equations Across Physics Domains](../../AAAI2026/physics/towards_a_foundation_model_for_partial_differential_equations_across_physics_dom.md)
- [\[ICLR 2026\] From Cheap Geometry to Expensive Physics: A Physics-agnostic Pretraining Framework for Neural Operators](../../ICLR2026/physics/from_cheap_geometry_to_expensive_physics_a_physics-agnostic_pretraining_framewor.md)

</div>

<!-- RELATED:END -->
