---
title: >-
  [Paper Note] Video Diffusion Avatars: Taming Video Diffusion Models into Controllable 3D Avatars
description: >-
  [ICLR 2027][Video Generation][Video Diffusion Model] Turns WAN-Animate-14B into a single-image 3D avatar with disentangled expression, Plucker-colored proxy mesh, and camera-triplet fine-tuning, cutting BecomingLit LPIPS by 29% and boosting JOD by 66%.
tags:
  - ICLR 2027
  - Video Generation
  - Video Diffusion Model
  - 3D Avatars
  - Expression Disentanglement
date: 2026-12-19
content_hash: 8963861003a3da18
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata/) for clean math rendering, diagrams, and cross-venue search.

# Video Diffusion Avatars: Taming Video Diffusion Models into Controllable 3D Avatars

**Conference**: ICLR 2027  
**arXiv**: [2610.23772](https://arxiv.org/abs/2610.23772)  
**OpenReview**: [https://openreview.net/forum?id=ZpqxgJ9Swp](https://openreview.net/forum?id=ZpqxgJ9Swp)  
**Paper**: [Project Page](https://simongiebenhain.github.io/video-diffusion-avatars/)  
**Code**: [https://github.com/SimonGiebenhain/video-diffusion-avatars](https://github.com/SimonGiebenhain/video-diffusion-avatars)  
**Area**: Video Generation  
**Keywords**: Video Diffusion Model, 3D Avatars, Expression Disentanglement, Camera and Pose Control, Novel-View Reenactment  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata/](https://en.papernotes.org/ICLR2027/video_generation/video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata/)  

## TL;DR
This paper introduces Video Diffusion Avatars (VDAs), which forego explicit 3DGS assets and 3DMM expression parameters by fine-tuning WAN-Animate-14B with disentangled expression codes, a Plucker-ray-colored proxy mesh, and public multi-view camera triplets, turning the video diffusion model itself into a single-image controllable 3D avatar that reduces face LPIPS by 29% and improves JOD by 66% on BecomingLit.

## Background & Motivation
Virtual avatars must render a specific person from a single reference image under independent, accurate control of facial expression, upper-body pose, and camera viewpoint while preserving subtle in-the-wild phenomena such as eyeglass refraction, cast shadows, and physically plausible hair and clothing dynamics. The dominant paradigm builds explicit volumetric representations—typically 3D Gaussian Splatting (3DGS) or voxel grids—driven by 3D morphable models (3DMMs) such as FLAME. This pipeline hits two fundamental ceilings: large-scale 3D human capture data is scarce and explicit renderers struggle with complex lighting, reflections, refractions, and dynamic hair, while linear 3DMM spaces miss micro-expressions, tongue motion, and mouth-interior details, losing further fidelity during 2D-to-3D registration.

Video diffusion models (VDMs) pretrained on internet-scale data, such as WAN-Animate-14B, already internalize strong priors over 3D geometry, photorealistic appearance, and physical motion. Yet existing VDM-based avatar systems either remain 2D portrait animators without explicit camera control (e.g., LivePortrait, X-NeMo, WAN-Animate) or use the diffusion model merely to synthesize multi-view images that are subsequently distilled into an explicit 3DGS asset (e.g., CAP4D, MVP4D), sacrificing rendering fidelity and physical priors for rendering speed. Replacing 3DMMs with learned expression encoders such as X-NeMo introduces a subtler obstacle exposed by the authors' DISTRACT benchmark: raw learned expression latents carry severe viewpoint bias (X-NeMo achieves only 18% Rank-1 viewpoint invariance), causing mouth shifts and expression distortion under novel viewpoints.

To resolve the tension between preserving internet-scale video priors and achieving decoupled, multi-view consistent 3D control over expression, pose, and camera, the paper discards both explicit 3D assets and 3DMM expression control. **Core idea: treat the video diffusion model itself as the avatar by explicitly disentangling viewpoint bias from learned expression codes, injecting camera viewpoint and neck/upper-body pose via a part-local Plucker-colored proxy mesh, and fine-tuning on public multi-view camera triplets (distinct reference, driving, and target cameras) for 34 hours on a single A100.**

## Method

### Overall Architecture
Given a single identity reference image $\mathbf{I}_{\text{ref}}$, a driving video $\mathbf{I}_{\text{drv}}^{1:L}$, and a target camera $\pi_{\text{tar}}$, Video Diffusion Avatars (VDAs) directly synthesize the target-view video $\hat{\mathbf{I}}_{\text{tar}}^{1:L}$ without constructing any explicit 3D asset. Built on WAN-Animate-14B with all DiT backbone blocks frozen, the pipeline splits conditioning into two clean pathways: an expression pathway extracts raw features with a frozen X-NeMo encoder, strips viewpoint bias via a disentangler, translates them into WAN-Animate's native expression format with a viewpoint-neutral camera code, and injects them through trainable face-fuser blocks; a geometry pathway combines a FLAME head tracked from the driving video with a SAM-3D-Body torso stabilized by pelvis-anchored kinematic fitting, colors each part in its own local frame using Plucker ray directions blended with Lambertian shading, and projects both the proxy mesh and 3D skeleton into $\pi_{\text{tar}}$ via zero-initialized encoders added to the noisy video latents. Fine-tuning with cross-view camera triplets under rectified-flow matching teaches multi-view consistency across 861.5M trainable parameters while preserving the pretrained video prior.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Input: Reference I_ref +<br/>Driving I_drv + Target Camera π_tar"] --> EX_RAW["Frozen X-NeMo Encoder<br/>Raw Expression Codes"]
    IN --> POSE_EST["FLAME Head Tracking +<br/>SAM-3D-Body Torso Estimation"]

    subgraph G1["Expression Disentanglement & Latent Translation"]
        direction TB
        EX_RAW --> DIS["Disentangler D^XN Removes View Bias<br/>→ Translator T Maps to WAN Space"]
        DIS --> ENT["Re-Entangle with Mean Camera Code<br/>Inject via Face Encoder & Face-Fusers"]
    end

    subgraph G2["Pelvis-Anchored Fitting & Part-Local Proxy Mesh"]
        direction TB
        POSE_EST --> KIN["Pelvis-Anchored Kinematic Fitting<br/>Eliminates Torso Drift & Jitter"]
        KIN --> MESH["Part-Local Plucker Coloring<br/>Render Proxy Mesh & Skeleton at π_tar"]
    end

    ENT --> DIT["WAN-Animate-14B Denoiser<br/>(Frozen DiT Blocks + Concat I_ref)"]
    MESH -->|Zero-Init P_mesh / P_skel| DIT
    DIT --> TRIP["Camera-Triplet Flow-Matching Fine-Tuning<br/>(Distinct Ref / Driver / Target Cameras)"]
    TRIP --> OUT["Output: Target-View Video Î_tar"]
```

### Key Designs

**1. Expression Disentanglement & Latent Translation: removing viewpoint bias from learned codes without disturbing WAN-Animate**

To surpass the expressiveness ceiling of FLAME (which omits tongue motion, mouth interior, and fine micro-expressions), the authors first introduce the DISTRACT benchmark on 16-camera NeRSemble sequences (500 viewpoint-invariance queries and 126 manually verified cross-identity queries) and evaluate 8 expression encoders. Raw learned embeddings are heavily dominated by viewpoint—X-NeMo scores only 18% Rank-1 on viewpoint invariance and WAN-Animate scores 21%—yet a lightweight two-layer MLP probe over the same frozen latents raises X-NeMo to 98% Rank-1 (and 76% identity invariance). Thus, fine expression cues are preserved but entangled with camera viewpoint.

To separate them, the method trains an encoder-agnostic disentangler-entangler pair (three-layer ReLU MLPs without latent normalization so expression intensity norms survive): the disentangler $\mathcal{D}$ splits a raw code into an expression latent $\mathbf{z}_{\text{ex}}$ and a camera latent $\mathbf{z}_{\text{cam}}$, while the entangler $\mathcal{E}$ reconstructs the original code. Training combines an L1 reconstruction loss, supervised contrastive losses across multi-view frames, and a cross-sample camera-swap cycle-consistency loss activated at epoch 35. Because X-NeMo yields the strongest expression probe yet lives in a different space from WAN-Animate-14B, an MLP translator $\mathcal{T}$ maps disentangled X-NeMo codes into WAN-Animate's expression space, and $\mathcal{E}^{\text{WAN}}$ re-entangles them with the training-set mean camera code $\bar{\mathbf{z}}_{\text{cam}}^{\text{WAN}}$:

$$\mathbf{z}_{\text{ex}}^{\text{WAN}} = \mathcal{T}\bigl(\mathbf{z}_{\text{ex}}^{\text{XN}}\bigr), \qquad \mathbf{z}_{\text{raw}}^{\text{WAN}} = \mathcal{E}^{\text{WAN}}\bigl(\mathbf{z}_{\text{ex}}^{\text{WAN}},\, \bar{\mathbf{z}}_{\text{cam}}^{\text{WAN}}\bigr)$$

This produces viewpoint-neutral codes in WAN-Animate's native format, which enter the denoiser through its pretrained face encoder and interleaved face-fuser blocks with minimal disruption to the pretrained weight space.

**2. Pelvis-Anchored Fitting & Part-Local Proxy Mesh: separating camera viewpoint from neck and upper-body pose**

WAN-Animate's native ViTPose 2D skeletons cannot be reprojected to novel viewpoints. Replacing them with per-frame 3D meshes from SAM-3D-Body aligned to the tracked FLAME head causes small facial alignment errors to amplify down the kinematic chain, making shoulders and hips visibly sway under oblique cameras; simple temporal smoothing removes high-frequency jitter but leaves low-frequency drift. Exploiting the seated capture setup of multi-view face datasets, the authors introduce pelvis-anchored kinematic fitting: a single global similarity transform and per-frame 6D joint angles are jointly optimized over the entire sequence to fit FLAME facial landmarks while pinning the pelvis and shoulders to their temporal medians with prior and smoothness regularization. On NeRSemble EXP-1 sequences with 37°–56° head rotations, this cuts shoulder wander from 11.2 mm to 0.07 mm and frame-to-frame jitter by 14× while keeping face residuals essentially unchanged (3.04 vs. 3.06 mm); at inference on non-seated subjects, it relaxes cleanly to temporal smoothing.

Because skeletons alone remain ambiguous for exact camera and head orientation, the method composites a pixel3DMM-tracked FLAME head (using identity shape from $\mathbf{I}_{\text{ref}}$) over the stabilized SAM-3D-Body torso and renders them separately at $\pi_{\text{tar}}$ (head composited on top to prevent interpenetration). The key trick is **part-local Plucker ray coloring**: each pixel $\mathbf{u}$ with unit world-space ray direction $\mathbf{d}(\mathbf{u})$ is rotated into the local frame $\mathbf{R}$ of the covering body part and blended equally with Lambertian shading $g(\mathbf{u})$:

$$\mathbf{c}(\mathbf{u}) = \tfrac{1}{2}\, g(\mathbf{u}) + \tfrac{1}{2} \cdot \tfrac{1}{2}\bigl(\mathbf{R}^{\top}\mathbf{d}(\mathbf{u}) + \mathbf{1}\bigr)$$

Head pixels use the FLAME head rotation $\mathbf{R}_{\text{h}}$, whereas torso pixels use a pelvis-aligned frame $\mathbf{R}_{\text{b}}$ whose up axis runs from the hip midpoint to the neck. Consequently, moving the camera shifts both head and torso colors together, while rotating the neck changes only the head's color relative to the torso—encoding camera viewpoint and neck rotation directly in RGB color contrast. The rendered proxy mesh is injected through a zero-initialized encoder $\mathcal{P}_{\text{mesh}}$ added to the noisy latents so initialization does not perturb the pretrained backbone.

**3. Camera-Triplet Flow-Matching Fine-Tuning: learning multi-view consistency efficiently while suppressing view leakage**

Since VDA builds no explicit 3D field, multi-view consistency must be learned from data. Using only public multi-view datasets (2,850 NeRSemble clips and 1,846 AVA-256 clips; 4,696 clips of 81 frames across 640 identities), each training example is formed as a camera triplet $(\pi_{\text{ref}}, \pi_{\text{drv}}, \pi_{\text{tar}})$ of three distinct cameras: a near-frontal reference image from $\pi_{\text{ref}}$, a near-frontal driving clip from $\pi_{\text{drv}}$ for expression and pose extraction, and a wide-viewpoint target clip from $\pi_{\text{tar}}$. Because the proxy mesh already pins down $\pi_{\text{tar}}$, any viewpoint information lingering in the expression code from $\pi_{\text{drv}}$ becomes actively misleading during reconstruction, causing gradients to suppress it naturally (even without the explicit disentangler, triplet supervision lifts the face-encoder output's DISTRACT Rank-1 from 0.244 to 0.792, whereas same-camera self-driven training stalls at 0.486).

To preserve WAN-Animate-14B's internet-scale prior (hair dynamics, shadows, glass refraction, and 360° back-of-head generalization), all DiT blocks, the VAE, and image/text encoders stay frozen without LoRA. Only 861.5M conditioning parameters are fine-tuned: face-fusers (839.0M), face encoder (17.8M), merged translator/entangler MLP (3.1M), X-NeMo expression head (0.8M), and skeleton/mesh encoders (0.3M each).

### Loss & Training
Fine-tuning uses only the standard rectified-flow matching loss with no auxiliary terms. Given target video latents $\mathbf{x}_0 = \mathcal{V}_{\text{enc}}(\mathbf{I}_{\text{tar}}^{1:L})$ and Gaussian noise $\boldsymbol{\epsilon}$, noised latents are $\mathbf{x}_\sigma = (1 - \sigma)\mathbf{x}_0 + \sigma\boldsymbol{\epsilon}$ and the denoiser predicts velocity $\mathbf{v} = \boldsymbol{\epsilon} - \mathbf{x}_0$ under a bell-shaped weighting $w(\sigma)$ peaking at $\sigma = 0.5$:

$$\mathcal{L} = \mathbb{E}\Bigl[w(\sigma)\,\bigl\lVert \mathbf{v}_\theta\bigl(\mathbf{x}_\sigma, \sigma;\, \mathbf{z}_{\text{ex}}^{1:L}, \mathbf{M}_{\pi_{\text{tar}}}^{1:L}, \mathbf{S}_{\pi_{\text{tar}}}^{1:L}, \mathbf{x}_{\text{ref}}\bigr) - \mathbf{v} \bigr\rVert^2\Bigr]$$

The reference latent $\mathbf{x}_{\text{ref}}$ is concatenated to the noisy latents and excluded from the loss. Training runs in two stages on a single 80 GB A100 (AdamW, weight decay $10^{-3}$, one 81-frame clip per step with 77 supervised frames, gradient clipping 1.0): 5,000 steps at $288 \times 512$ (25.8 h) followed by 250 steps at $576 \times 1024$ (8.1 h), totaling roughly 34 hours. Inference uses 20 Euler steps. As a speed proof of concept, the appendix also distills the model via Self Forcing (~60 A100 GPU hours, rank-128 LoRA, 4-latent-frame block-causal attention, and a rolling KV cache with two frame sinks) into a 4-step causal student running at 4.8 FPS at $288 \times 512$ over 1,000+ frames.

## Key Experimental Results

### Main Results
Evaluations are conducted on two held-out multi-view benchmarks unseen by all methods—BecomingLit (25 self-reenactment and 13 cross-reenactment clips; driver-to-target azimuth gap 35°–101°) and Multiface (22 self-reenactment clips; azimuth gap 40.5°–90.1°)—plus the monocular in-the-wild VFHQ-test set (44 clips). Baselines span single-image 3DGS avatars (LAM, FlexAvatar, UIKA) and diffusion-to-3DGS pipelines (CAP4D plus its diffusion module MMDM, and MVP4D's video-diffusion module MMVDM). Pixel metrics are computed over aligned face crops, and expression similarity is scored in third-party DECA FLAME space to avoid circular evaluation in X-NeMo's latent space.

| Method | BecomingLit Self PSNR ↑ / LPIPS ↓ / JOD ↑ | BecomingLit Self ID ↑ / Expr ↑ / AKD ↓ | Multiface Self PSNR ↑ / LPIPS ↓ / JOD ↑ | Multiface Self ID ↑ / Expr ↑ / AKD ↓ | BecomingLit Cross ID ↑ / Expr ↑ / AKD ↓ |
|--------|-------------------------------------------|----------------------------------------|-----------------------------------------|--------------------------------------|-----------------------------------------|
| LAM | 18.95 / 0.408 / 2.00 | 0.295 / 0.670 / 0.103 | 19.83 / 0.415 / 1.92 | 0.334 / 0.528 / 0.114 | 0.314 / 0.623 / 0.091 |
| FlexAvatar | 20.55 / 0.327 / 2.28 | 0.624 / 0.890 / 0.086 | 19.45 / 0.364 / 2.33 | 0.645 / 0.850 / 0.092 | 0.570 / 0.700 / 0.130 |
| UIKA | 20.37 / 0.327 / 2.34 | 0.532 / 0.865 / 0.076 | 20.76 / 0.332 / 2.41 | 0.571 / 0.805 / 0.072 | 0.493 / 0.775 / 0.084 |
| MMDM (CAP4D diff.) | 20.85 / 0.283 / 1.56 | 0.555 / 0.853 / 0.058 | 21.02 / 0.270 / 1.35 | 0.608 / 0.840 / 0.063 | 0.522 / 0.780 / 0.069 |
| MVP4D (MMVDM) | 20.16 / 0.282 / 1.85 | 0.490 / 0.831 / 0.063 | 21.64 / 0.273 / 1.64 | 0.531 / 0.828 / 0.060 | 0.480 / 0.755 / 0.074 |
| CAP4D (full) | 20.73 / 0.322 / 2.40 | 0.562 / 0.852 / 0.059 | 21.40 / 0.303 / 2.49 | 0.608 / 0.826 / 0.059 | 0.529 / 0.770 / 0.070 |
| **Ours (VDA)** | **22.43 / 0.202 / 3.99** | **0.699 / 0.920 / 0.055** | **22.56 / 0.201 / 3.49** | **0.719 / 0.862 / 0.057** | **0.623 / 0.808 / 0.066** |

On VFHQ-test, VDA likewise sweeps every metric (PSNR 24.9 vs. 22.2, LPIPS 0.024 vs. 0.040, JOD 5.0 vs. 3.4, Expr 0.931 vs. 0.842). To directly verify 3D multi-view consistency, a static 3DGS scene is fitted to 77 frames generated along a closed ellipse with frozen expression and evaluated at 16 held-out real rig cameras (n=13):

| Method | 3DGS Probe PSNR ↑ | LPIPS ↓ | ID ↑ | Expr ↑ |
|--------|-------------------|---------|------|--------|
| UIKA | 21.96 | 0.244 | 0.697 | 0.868 |
| FlexAvatar | 23.28 | 0.203 | 0.753 | 0.941 |
| MMDM | 23.28 | 0.242 | 0.722 | 0.871 |
| MVP4D | 21.99 | 0.275 | 0.687 | 0.889 |
| FaceCam | 18.86 | 0.292 | 0.731 | 0.922 |
| **Ours (VDA)** | **23.69** | **0.192** | **0.869** | **0.968** |

On the released self-reenactment examples of concurrent work FactorPortrait (a distribution favoring FactorPortrait without ground-truth camera parameters), VDA still leads in quality, identity, and expression (PSNR 24.75 vs. 24.71, LPIPS 0.0190 vs. 0.0208, ID 0.803 vs. 0.747, Expr 0.969 vs. 0.946).

### Ablation Study
Ablations on BecomingLit v3 self-reenactment (n=25; note that JOD values in this table follow the ablation evaluation protocol and should be compared within-table):

| Config | PSNR ↑ | LPIPS ↓ | JOD ↑ | ID ↑ | Expr ↑ | AKD ↓ | APD(°) ↓ | Note |
|--------|--------|---------|-------|------|--------|-------|----------|------|
| WAN-Animate (frozen) | 16.87 | 0.2582 | 3.897 | 0.5825 | 0.8279 | 0.0813 | 6.06 | Native code + 2D skeleton fails under novel views |
| + Training-free disent. | 17.03 | 0.2584 | 3.934 | 0.6044 | 0.8386 | 0.0791 | 5.72 | View-neutral code alone gives only slight gain |
| Ours, WAN native expr. | 21.52 | 0.2098 | 4.438 | 0.7012 | 0.9115 | 0.0532 | 4.06 | Remains competitive; recipe is encoder-agnostic |
| + Frozen face-fusers | 19.67 | 0.2806 | 4.052 | 0.6534 | 0.8175 | 0.0808 | 6.03 | Freezing fusers severely hurts quality & expression |
| Ours, no disent. (triplets kept) | 22.06 | 0.2048 | 4.608 | 0.6927 | 0.9099 | 0.0550 | 3.94 | Camera triplets alone induce strong view invariance |
| Ours, no disent. + self-driven | 20.69 | 0.2207 | 4.613 | 0.6866 | 0.8744 | 0.0608 | 4.51 | Same-camera supervision degrades pose & expression |
| Ours, zeroed expr. codes | 21.61 | 0.2052 | 4.609 | 0.6896 | 0.8796 | 0.0561 | 3.96 | Falls back to FLAME proxy mesh; loses micro-expressions |
| Ours, no proxy mesh (2D skel.) | 18.34 | 0.2503 | 4.196 | 0.6840 | 0.9124 | 0.0722 | 4.93 | Largest drop: -4.09 dB PSNR, worse AKD |
| Ours, random corpus | 21.71 | 0.2487 | 4.462 | 0.6881 | 0.8954 | 0.0661 | 4.75 | Curated expression-rich clips improve every metric |
| **Ours (full model)** | **22.43** | **0.2021** | **4.638** | **0.6989** | **0.9201** | **0.0549** | **3.97** | Best overall performance |

### Key Findings
- **The proxy mesh is the single largest contributor to camera and pose accuracy**: Removing it drops PSNR by 4.09 dB (22.43 → 18.34) and raises AKD from 0.0549 to 0.0722 while leaving expression fidelity nearly intact (0.9124 vs. 0.9201), confirming clean functional separation between the expression latent and the geometric proxy.
- **Cross-view camera triplets induce emergent view invariance**: Even without the explicit disentangler, triplet fine-tuning pushes the face-encoder output's DISTRACT Rank-1 from 0.244 to 0.792 (vs. 0.486 for self-driven training); pairing it with explicit disentanglement achieves the best PSNR and expression fidelity.
- **Freezing DiT blocks while fine-tuning face-fusers preserves broad generalization**: The full model generalizes to 360° back-of-head orbits beyond the training rig, glasses refraction, cast shadows, and stylized characters; freezing face-fusers drops PSNR by 1.85 dB and Expr by nearly 0.10, showing that fusers are the critical adaptation interface.
- **Streaming distillation demonstrates a viable path to fast long-horizon synthesis**: The 4-step Self Forcing student cuts per-clip denoising time by ~11× (21.2 min → 1.9 min) while matching or slightly exceeding ID (0.714 vs. 0.699) and AKD (0.051 vs. 0.055), at a moderate trade-off in PSNR/LPIPS/JOD (21.81 / 0.217 / 3.57), and stays stable over 1,029 frames (41 s) without chunked-window drift.

## Highlights & Insights
- **DISTRACT turns an empirical failure into a clean diagnosis**: By pairing a dual-axis (viewpoint and identity) retrieval benchmark with a two-layer MLP probe, the authors prove that learned encoders like X-NeMo do not lose expression fidelity—they entangle it with viewpoint, directly motivating lightweight disentanglement and latent translation.
- **Part-local Plucker ray coloring is an elegant geometric conditioning trick**: Rotating camera rays into separate head and torso local frames before blending with Lambertian shading turns camera movement into a global color shift and neck rotation into a head-vs-torso color contrast, letting the VDM disambiguate both degrees of freedom with zero extra architectural complexity.
- **34-hour single-GPU fine-tuning unlocks a 14B video prior using only public data**: Freezing DiT blocks, zero-initializing the mesh encoder, and training on 4,696 public multi-view camera triplets avoids proprietary datasets and noisy 3DGS pseudo ground truth while retaining hair dynamics, refractions, and 360° synthesis—a recipe transferable to full-body controllable avatars and camera-controlled video editing.
- **Static 3DGS distillation probe objectively quantifies implicit 3D consistency**: Fitting a static 3DGS to generated elliptical trajectories and scoring against held-out real rig cameras converts the multi-view consistency of an implicit video model into a strict, apples-to-apples metric.

## Limitations & Future Work
- **High inference latency prevents real-time interaction**: The full 20-step model takes roughly 12 minutes for 77 frames at $576 \times 1024$ on one A100 (21.2 min pure denoising under the Table 9 benchmark setting), and even the 4-step Self Forcing prototype runs at 4.8 FPS at $288 \times 512$ with noticeable quality loss compared to real-time 3DGS avatars.
- **Baked-in lighting and fixed clip length**: Illumination is tied to the single reference image rather than being explicitly relightable, and the bidirectional base model suffers temporal drift on long sequences without autoregressive distillation.
- **Fixed expression space and backbone coupling**: The expression encoder (X-NeMo) is not trained end-to-end with the denoiser, and the conditioning injection relies on WAN-Animate-14B's interleaved face-fuser architecture, leaving transfer to other VDM backbones to be verified.
- **Seated capture assumption in training preprocessing**: Pelvis-anchored kinematic fitting assumes a stationary pelvis during multi-view capture; although inference relaxes this to temporal smoothing, robustness under vigorous locomotion or full-body occlusion remains untested.

## Related Work & Insights
- **vs FlexAvatar / LAM / UIKA (single-image 3DGS avatars)**: These methods reconstruct explicit 3DGS assets driven by 3DMMs and offer real-time rendering once built; VDA trades real-time speed for direct VDM synthesis and disentangled latent expression control, outperforming them across image quality, micro-expressions, physical effects, and even the 3DGS consistency probe.
- **vs CAP4D / MVP4D (diffusion-distilled 3DGS avatars)**: They synthesize FLAME-conditioned multi-view images/videos and distill them into explicit 3DGS, losing sharpness and non-rigid physics in the distillation step; VDA eliminates the 3D asset entirely to preserve the full video prior and lift the 3DMM expression ceiling.
- **vs FaceCam / WAN-Animate / X-NeMo (VDM portrait animation)**: WAN-Animate and X-NeMo lack explicit 3D camera control, whereas FaceCam controls camera viewpoint without expression control; VDA unifies independent camera, upper-body pose, and debiased expression control in one pretrained VDM using public data.
- **vs FactorPortrait (concurrent controllable VDM avatar)**: FactorPortrait targets similar control factors but relies on proprietary data and lower-fidelity 3DGS pseudo ground truth without public code or weights; VDA trains on public real multi-view triplets in 34 hours on one GPU and preserves identity and expression better under large viewpoint shifts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks away from both 3DMM expression control and explicit 3DGS rendering with a tightly motivated pipeline from DISTRACT diagnosis to part-local Plucker coloring and camera-triplet fine-tuning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers three unseen benchmarks, a static 3DGS consistency probe, concurrent closed-source comparison, comprehensive ablations, and a 4-step streaming distillation prototype.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, disciplined math, and unusually transparent appendices detailing kinematic fitting, disentanglement, and training hyperparameters.
- Value: ⭐⭐⭐⭐⭐ Public data, 34-hour single-A100 training, and planned full code/checkpoint release establish a highly practical foundation for controllable video-diffusion avatars.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Zero-1-to-A: Zero-Shot One Image to Animatable Head Avatars Using Video Diffusion](../../CVPR2025/video_generation/zero-1-to-a_zero-shot_one_image_to_animatable_head_avatars_using_video_diffusion.md)
- [\[ICLR 2027\] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)
- [\[ECCV 2024\] VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models](../../ECCV2024/video_generation/vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models.md)
- [\[CVPR 2026\] Pantheon360: Taming Digital Twin Generation via 3D-Aware 360° Video Diffusion](../../CVPR2026/video_generation/pantheon360_taming_digital_twin_generation_via_3d-aware_360_video_diffusion.md)
- [\[ICLR 2027\] Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)

</div>

<!-- RELATED:END -->
