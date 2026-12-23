---
title: >-
  [Paper Note] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction
description: >-
  [NeurIPS 2026][3D Vision][3D Scene Reconstruction] Bridges object-level 3D generative priors (Trellis.2) to scene scale via projection-based conditioning over overlapping spatial chunks, producing high-fidelity PBR meshes.
tags:
  - 3D Reconstruction & Rendering
  - 3D Vision
  - 3D Scene Reconstruction
  - Generative Priors
  - Flow Matching
date: 2026-10-27
content_hash: 616e9a23fa903620
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23888](https://arxiv.org/abs/2605.23888)  
**OpenReview**: [https://openreview.net/forum?id=eUqP4liWTd](https://openreview.net/forum?id=eUqP4liWTd)  
**Paper**: [https://arxiv.org/abs/2605.23888](https://arxiv.org/abs/2605.23888)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: 3D scene reconstruction, generative priors, multi-view 3D generation, flow matching, PBR mesh reconstruction  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction/)  

## TL;DR
GenRecon formulates multi-view 3D scene reconstruction as conditional 3D generation over overlapping spatial chunks, lifting Trellis.2 object-level generative priors to scene scale via projection-based conditioning to directly synthesize high-fidelity PBR meshes.

## Background & Motivation
Reconstructing high-fidelity 3D scenes from multi-view RGB images is a foundational problem in computer vision and computer graphics, critical for AR/VR, robotics, embodied simulation, and digital content creation. For downstream graphics and gaming pipelines, reconstruction must deliver assets with complete, watertight surfaces and physically based rendering (PBR) materials that support relighting and editing. However, recovering 3D structure from multi-view 2D images is an inherently underconstrained inverse problem; real-world environments frequently exhibit textureless walls, repetitive patterns, large camera baselines, and severe occlusions, causing photometric correspondence to fail.

Existing reconstruction paradigms face severe limitations when held to this high fidelity standard. Per-scene optimization frameworks such as COLMAP, NeuS, MonoSDF, and 2D/3D Gaussian Splatting rely strictly on multi-view triangulation and photoconsistency, which frequently leads to missing surfaces, floating artifacts, or oversmoothed geometry in sparsely observed or occluded regions. Feed-forward geometric foundation models like DUSt3R, Depth Anything 3, and FineRecon introduce learned geometric priors, but as deterministic regressors, they cannot hallucinate coherent geometry in unobserved areas and primarily output unstructured depth maps, point clouds, or Gaussians rather than editable PBR meshes. Conversely, native 3D generative shape models such as Trellis.2 synthesize complete geometry and detailed PBR textures with remarkable fidelity, but their single-image, pose-free conditioning regimes cannot consume multi-view inputs or align generated assets within a shared global coordinate frame.

The opportunity lies in tightly coupling multi-view geometric reconstruction with strong 3D generative shape priors. **Core idea: cast multi-view scene reconstruction as conditional 3D flow-matching generation over overlapping spatial chunks, introducing a projection-based, permutation-invariant 3D conditioning pathway that grounds the generative model in the metric scene frame and jointly synthesizes seamless scene-level PBR meshes.**

## Method

### Overall Architecture
GenRecon takes as input an unordered, sparse set of $N$ RGB images $\{I_n\}_{n=1}^N$. It first executes Structure-from-Motion (COLMAP) to calibrate camera intrinsics $\{K_n\}$, extrinsics $\{T_n\}$, and a sparse point cloud $P$. After statistical outlier filtering, the scene volume is bounded by a spatial bounding box $\mathcal{B}$ and partitioned into a set of fixed-size cubic chunks $\mathcal{C} = \{c_1, \dots, c_K\}$ with canonical volume $V_c = [0, L]^3$ and world translation $t_c \in \mathbb{R}^3$, enforcing a minimum overlap margin $m = 0.25$ between neighboring chunks.

The generative backbone builds upon Trellis.2, a flow-matching model that denoises coarse occupancy latents (resolution 16) followed by sparse high-resolution geometry and PBR texture latents (resolution 32). GenRecon constructs a global 3D conditioning grid $G$ by extracting dense 2D features with DINOv3, backprojecting them into 3D voxel space using camera geometry, and aggregating features across views in a permutation-invariant manner. At test time, all chunks are denoised jointly in a single flow-matching trajectory guided by cropped conditioning grids $G^{(c)}$, synchronizing overlaps via MultiDiffusion with a boundary-sensitive weighting mechanism, and decoded into a cohesive scene-level PBR mesh $\mathcal{M}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view RGB images + SfM camera poses and sparse points"] --> B["Scene bounding box estimation & overlapping chunk tiling"]
    B --> C["Projection-based spatially grounded feature lifting<br/>DINOv3 2D features unprojected into local 3D voxel grid"]
    C --> D["Permutation-invariant cross-view residual aggregation<br/>Compute cross-view mean/variance and adaptive weighting"]
    D --> E["Global 3D conditioning crop & residual injection into DiT"]
    E --> F["Joint chunk flow matching with boundary-sensitive sync<br/>MultiDiffusion joint denoising with outer boundary masking"]
    F --> G["Trellis.2 decoding to complete scene-level PBR mesh ℳ"]
```

### Key Designs

**1. Projection-based spatially grounded feature lifting: grounding pose-free object priors into metric scene space**

Pretrained shape generative models like Trellis.2 take single unposed images via cross-attention, causing the scale, position, and orientation of generated content to be governed solely by the training prior. Direct application to scene chunks results in severe coordinate drift and geometric misalignment across views. GenRecon overcomes this by replacing cross-attention with an explicit 3D projection-based conditioning pathway.

For each chunk $c$ with associated views $\mathcal{V}_c$, each input view is encoded into dense 2D feature map $F_n$ using DINOv3. For every voxel $x \in V_c$ within the chunk's canonical volume, its physical 3D coordinate is projected onto view $n$'s image plane:
$$\pi_n(x) = K_n T_n^{-1}(x + t_c)$$
and the corresponding visual feature is retrieved as $G_n^{(c)}(x) = F_n(\pi_n(x))$. This perspective unprojection ties every conditioning feature to an explicit 3D metric coordinate, enforcing strict multi-view geometric consistency and pose control by construction. Conditioning features are injected into all 30 DiT blocks via zero-initialized residual projections, ensuring full preservation of the pretrained generative prior upon initialization.

**2. Permutation-invariant cross-view residual aggregation: order-free fusion of variable-view observations**

In unconstrained multi-view captures, the number of cameras observing a given chunk varies widely, and viewpoints have no natural ordering. Concatenation or ordered cross-attention overfits to view order and fails to handle arbitrary camera counts.

GenRecon implements an IBRNet-style permutation-invariant aggregation module. For each voxel with retrieved per-view features $\{f_i\}_{i=1}^N$, the network computes global cross-view statistics:
$$\mu = \frac{1}{N}\sum_{i=1}^N f_i, \quad \sigma^2 = \frac{1}{N}\sum_{i=1}^N f_i^2 - \mu^2$$
which capture multi-view photometric consistency. Two lightweight MLPs sharing input $[f_i, \mu, \sigma^2]$ compute refined per-view features $f'_i$ and attention-style aggregation logits $w_i$:
$$f'_i = \mathrm{MLP}_{\text{feat}}([f_i, \mu, \sigma^2]), \quad w_i = \mathrm{MLP}_{\text{weight}}([f_i, \mu, \sigma^2])$$
The aggregated voxel feature is the cross-view mean plus a softmax-weighted residual:
$$f_{\text{out}} = \mu + \sum_{i=1}^N \alpha_i f'_i, \quad \text{where } \alpha_i = \mathrm{softmax}_i(w_i)$$
The final layer of $\mathrm{MLP}_{\text{feat}}$ is zero-initialized so training starts seamlessly from simple cross-view averaging. This formulation remains permutation-invariant, accommodates arbitrary numbers of views, and adaptively downweights occluded or erroneous projections.

**3. Joint chunk flow matching with boundary-sensitive synchronization: seamless scaling without boundary seams**

Generating large-scale scenes in a single forward pass causes memory exhaustion and resolution dilution, whereas independent per-chunk generation introduces glaring seam artifacts, cracks, and textural discontinuities at chunk interfaces. GenRecon coordinates all chunks through MultiDiffusion-style joint flow matching and incorporates a boundary-sensitive synchronization scheme.

During generation, a global noisy latent grid $z_t$ spans the entire scene bounding box. At each flow-matching step $t$, chunk latents $z_t^{(c)}$ are cropped, denoised by $\Phi$, and merged back into the global latent grid via normalized overlap averaging:
$$z_{t-1}(x) = \frac{1}{\sum_{c\in\mathcal{C}} M_c(x)} \sum_{c\in\mathcal{C}} M_c(x) \hat{z}_{t-1}^{(c)}(x)$$
where $M_c(x) \in \{0, 1\}$ indicates whether voxel $x$ resides in chunk $V_c$. In high-resolution geometry and PBR texture stages, voxels along the outermost boundary rows ($b = 1$) lack sufficient receptive field context and carry systematic boundary bias. GenRecon's boundary-sensitive synchronization excludes boundary voxels from contributing to the cross-chunk average while still updating them with interior predictions from neighboring overlapping chunks. This interior-driven healing completely eliminates seam artifacts across the global reconstructed mesh.

### Loss & Training
GenRecon employs parameter-efficient fine-tuning (PEFT). All Trellis.2 backbone parameters remain frozen, with rank-8, scaling-16 LoRA adapters attached to all attention layers alongside the newly added 3D conditioning pathway. Training data comprises 5,000 synthetic rooms from SAGE-10k (15,000 rotated chunks) and 1,200 houses from 3D-FRONT for occupancy pretraining. The model is optimized using AdamW with a learning rate of $1 \times 10^{-4}$ (weight decay 0.01) for conditioning modules and $3 \times 10^{-5}$ (weight decay 0.0) for LoRA adapters. The number of conditioning views per chunk is uniformly sampled from 1 to 16, with 10% classifier-free guidance condition dropout. At test time, chunk size is set to $1.11 \times \text{scene height}$ with minimum overlap $m = 0.25$, sampling via 12 flow-matching steps.

## Key Experimental Results

### Main Results
Evaluation is performed on unseen scenes from real-world ScanNet++ (25 scenes, 8 input views) and synthetic 3D-FRONT. Comparisons against five dominant paradigms (2DGS, MonoSDF, DA3 with TSDF fusion, FineRecon, and Murre) on ScanNet++ are summarized below:

| Method | Depth MAE (m) ↓ | Depth RMSE (m) ↓ | Normal Err. (°) ↓ | Normal LPIPS ↓ | Completeness ↑ | 3D Chamfer (m) ↓ | 3D F-score@10cm ↑ | 3D Normal Consistency ↑ |
|--------|-----------------|------------------|-------------------|----------------|----------------|------------------|-------------------|-------------------------|
| 2DGS | 0.2599 | 0.4535 | 35.9195 | 0.7047 | 0.7202 | 0.2181 | 0.4870 | 0.4903 |
| MonoSDF | 0.2496 | 0.3812 | 20.2113 | 0.4201 | 0.9716 | 0.1250 | 0.6317 | 0.7039 |
| DA3 (TSDF) | 0.1235 | 0.2428 | 26.2189 | 0.6562 | 0.8404 | 0.0998 | 0.6905 | 0.7140 |
| FineRecon | 0.0939 | 0.2147 | 19.1835 | 0.4888 | 0.8707 | 0.0819 | 0.7694 | 0.7851 |
| Murre | 0.1072 | 0.2524 | 23.2825 | 0.6141 | 0.7300 | 0.0978 | 0.7263 | 0.7125 |
| **Ours (GenRecon)** | **0.1024** | **0.2100** | **16.0179** | **0.3411** | **0.9904** | **0.0688** | **0.7771** | **0.7860** |

On synthetic 3D-FRONT, GenRecon achieves an even wider performance margin, reducing 3D Chamfer distance to 0.0638 m (compared to 0.1584 m for Murre) and elevating F-score@10cm to 0.8655 (vs. 0.6014 for Murre), with a surface completeness of 0.9871.

### Ablation Study
The ablation study on held-out SAGE-10k chunks evaluates the projection-based 3D conditioning pathway and the number of conditioning views:

| Configuration | Views | 3D Conditioning | 3D Chamfer (m) ↓ | F-score@10cm ↑ | Normal Consistency (20cm cap) ↑ | Note |
|---------------|-------|-----------------|------------------|----------------|---------------------------------|------|
| Vanilla Trellis.2 | 1 img | None | 0.3450 | 0.2067 | 0.2341 | Fails on scene chunks due to lack of visibility & pose |
| Scene FT w/o 3D cond | 1 img | None | 0.2578 | 0.3666 | 0.3549 | Plausible local shapes but incorrect global pose |
| Full GenRecon | 1 img | Yes | 0.1345 | 0.6312 | 0.6349 | Enables pose-correct generation from a single view |
| Full GenRecon | 2 img | Yes | 0.0812 | 0.7608 | 0.7688 | Increased coverage markedly improves accuracy |
| Full GenRecon | 4 img | Yes | 0.0420 | 0.9070 | 0.8411 | Reduces unobserved hallucination |
| **Full GenRecon** | **8 img** | **Yes** | **0.0291** | **0.9683** | **0.8804** | Full model reaches near-ground-truth reconstruction |

### Key Findings
- **3D conditioning is essential for spatial pose control**: Fine-tuning Trellis.2 on scene data without the 3D condition yields plausible fragments that drift arbitrarily in space (Chamfer 0.2578 m). Injecting the projection-based 3D condition anchors generation directly to ground-truth coordinates, reducing Chamfer distance to 0.1345 m.
- **Robustness under extreme view sparsity**: From just a single input image, GenRecon reconstructs complete, pose-aligned 3D geometry with an F-score of 0.6312, scaling smoothly to 0.9683 as input views increase to 8.
- **Superior completeness over deterministic methods**: On real ScanNet++ scans, GenRecon achieves 0.9904 completeness, drastically outperforming 2DGS (0.7202) and Murre (0.7300) by utilizing its generative prior to complete unobserved and occluded regions.

## Highlights & Insights
- **Generalizing single-image object priors to multi-view scenes**: Instead of training a scene-scale generative foundation model from scratch, GenRecon reuses Trellis.2 via a 3D unprojection pathway and parameter-efficient LoRA adapters, drastically cutting training overhead while preserving asset fidelity.
- **Boundary-sensitive flow-matching synchronization**: Excluding outer boundary rows from MultiDiffusion aggregation while updating them with interior-backed predictions resolves seam discontinuities across overlapping chunks, providing an elegant engineering recipe for tiled 3D diffusion.
- **Direct PBR mesh synthesis for standard graphics pipelines**: By avoiding Poisson meshing or discrete Gaussian primitives, GenRecon outputs clean triangle meshes with albedo, roughness, and metallic channels ready for immediate import into game engines and physics simulators.

## Limitations & Future Work
- **Non-Lambertian surfaces**: Reconstructions on highly transparent glass or reflective mirrors degrade due to underrepresentation of such materials in the synthetic SAGE-10k dataset.
- **Vertical height constraints**: The current chunking protocol is tailored for standard indoor scenes with ceilings under ~5 m; complex multi-story structures require adaptive hierarchical chunking.
- **Hallucination vs. accuracy trade-off**: In severely unobserved areas with no photographic coverage, the generative prior occasionally synthesizes plausible but hallucinatory geometry.
- **Material accuracy gap**: Because PBR textures in SAGE-10k are pseudo-ground-truth predicted by VLMs, recovered material channels do not yet match dedicated laboratory-measured SVBRDF estimation pipelines.

## Related Work & Insights
- **vs. 2DGS / NeuS (Per-scene Optimization)**: Optimization methods rely on dense multi-view ray intersections and fail in sparse or textureless areas; GenRecon leverages strong generative shape priors to complete watertight structures in occluded regions.
- **vs. Depth Anything 3 / FineRecon (Feed-forward Depth & TSDF)**: Feed-forward depth models are deterministic regressors unable to generate unobserved surfaces, yielding fragmented meshes; GenRecon performs joint generative completion in 3D latent space, outputting complete PBR meshes.
- **vs. Pixal3D / ReconViaGen (Multi-view Object Generation)**: Pixal3D concurrently explores 3D feature backprojection but remains limited to single untextured objects; GenRecon scales to multi-chunk large scenes with full PBR textures.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to lift state-of-the-art object-level 3D generative priors (Trellis.2) to scene-scale PBR mesh reconstruction via projection-based multi-view conditioning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous 2D/3D evaluation spanning real-world ScanNet++ and synthetic 3D-FRONT, comprehensive ablations, and relighting visualizations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, well-structured methodology, and self-consistent mathematical definitions.
- Value: ⭐⭐⭐⭐⭐ Bridges the gap between 3D generative modeling and metric scene reconstruction, offering immediate utility for gaming, simulation, and robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] WorldStereo: Bridging Camera-Guided Video Generation and Scene Reconstruction via 3D Geometric Memories](https://en.papernotes.org/CVPR2026/3d_reconstruction/worldstereo_bridging_camera-guided_video_generation_and_scene_reconstruction_via/)
- [\[NeurIPS 2026\] VolFill: Single-View Amodal 3D Scene Reconstruction with Volumetric Flow Matching](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/volfill_single-view_amodal_3d_scene_reconstruction_with_volumetric_flow_matching/)
- [\[ECCV 2026\] FixAnything: 3D-Consistent Rendering Refinement via Video Generative Priors](https://en.papernotes.org/ECCV2026/3d_reconstruction/fixanything_3d-consistent_rendering_refinement_via_video_generative_priors/)
- [\[NeurIPS 2026\] Déjà View: Looping Transformers for Multi-View 3D Reconstruction](déjà_view_looping_transformers_for_multi-view_3d_reconstruction.md)
- [\[ECCV 2026\] Physically Grounded 3D Generative Reconstruction under Hand Occlusion using Proprioception and Multi-Contact Touch](https://en.papernotes.org/ECCV2026/3d_reconstruction/physically_grounded_3d_generative_reconstruction_under_hand_occlusion_using_prop/)

</div>

<!-- RELATED:END -->
