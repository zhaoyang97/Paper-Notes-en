---
title: >-
  [Paper Note] CityRAG: Stepping Into a City via Spatially-Grounded Video Generation
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][video_generation][spatially-grounded video generation] Generates minutes-long, 3D-consistent city walkthrough videos adhering to real-world geography by retrieving geo-registered street view panoramas and disentangling static and transient scene attributes via temporally unaligned training.
tags:
  - NeurIPS 2026
  - video_generation
  - spatially-grounded video generation
  - retrieval-augmented generation
  - world models
date: 2026-10-29
content_hash: 18a4a4b2a0d1c7c0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/city_rag_stepping_into_a_city_via_spatially_grounded_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/city_rag_stepping_into_a_city_via_spatially_grounded_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# CityRAG: Stepping Into a City via Spatially-Grounded Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2604.19741](https://arxiv.org/abs/2604.19741)  
**Code**: [https://city-rag.github.io/](https://city-rag.github.io/)  
**Area**: Video Generation  
**Keywords**: spatially-grounded video generation, retrieval-augmented generation, street view simulation, diffusion transformer, 3D world models  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/city_rag_stepping_into_a_city_via_spatially_grounded_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/city_rag_stepping_into_a_city_via_spatially_grounded_video_generation/)  

## TL;DR
CityRAG retrieves geo-registered street view panorama sequences as an external spatial memory, using temporally unaligned training within a Wan 2.1 DiT to semantically disentangle static geometry from transient environmental factors, enabling minutes-long 3D-consistent walkthrough video generation that adheres to user trajectories and physical real-world layouts.

## Background & Motivation
Recent generative video models have achieved remarkable visual quality in text-to-video (T2V) and image-to-video (I2V) synthesis, generating realistic scene continuations guided by text prompts or single-frame conditions. However, for high-stakes real-world applications such as autonomous driving simulation, robotics training, and virtual tourism, generating merely plausible imagery through ungrounded generative priors is insufficient. Autonomous driving simulators require virtual agents to navigate accurately within specific real-world cities under arbitrary lighting, seasonal changes, and dynamic traffic flows—where the actual geometric layout of roads, buildings, traffic signals, and landmarks must strictly replicate physical reality rather than AI hallucinations.

Traditional 3D representations such as Neural Radiance Fields (NeRFs) and 3D Gaussian Splatting (3DGS) provide geometric fidelity but demand dense, synchronized multi-view captures of a static moment, rendering them incapable of synthesizing realistic independent traffic motion or arbitrary dynamic weather adaptations. Conversely, standard video diffusion models rely heavily on parameterized weights and cannot integrate on-the-fly external spatial knowledge during test-time inference. The fundamental tension lies between the generative model's dynamic physical priors and the rigid requirement for precise, large-scale physical grounding: generative models produce fluid motion and transient styling without spatial truth, while classical 3D scene databases contain accurate real-world layouts but cannot animate dynamic agents or adapt to diverse lighting.

To resolve this dilemma, this paper proposes CityRAG, a retrieval-augmented video generative framework. Rather than forcing the neural network to memorize every city structure across the planet, CityRAG accesses massive geo-registered street view databases as an external spatial memory. **The core idea is to train a video diffusion transformer on temporally unaligned paired street view sequences—capturing the same geographic path under diverse times and lighting conditions—to decouple static physical geometry from transient dynamic attributes, retrieving geo-registered video frames along user-defined trajectories at inference time to ground video generation in real physical cityscapes.**

## Method

### Overall Architecture
CityRAG is not trying to replay a street-view recording. It generates a video that continues a starting image while showing the real street layout along a specified camera trajectory. At inference, Street View Retrieval and Stitching supplies reference footage, Geospatial Cross-Attention reads it for static layout, and Camera Pose Residuals control how the viewpoint moves. Wan 2.1 (14B)'s existing image-to-video (I2V) pathway uses the starting image for lighting and the initial state of moving objects. After generating a clip, the model starts the next round with the last frame and updated location. Training on Misaligned Pairs is part of fine-tuning, not a step in each inference round.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Starting image and location<br/>Target camera trajectory"] --> R["Street View Retrieval and Stitching"]
    R --> G["Geospatial Cross-Attention"]
    A --> P["Camera Pose Residuals"]
    A -->|Starting image| D["Wan 2.1 video denoising"]
    G --> D
    P --> D
    D --> O["Generated video clip"]
    O -->|Last frame and updated location| A
    T["Training on Misaligned Pairs<br/>Target and reference from different captures"] -.->|Fine-tuning only| D
```

### Key Designs

**1. Street View Retrieval and Stitching: Covering the requested trajectory with reference footage**

The street-view database may not contain a single recording that covers the entire requested trajectory. The authors collected 5.5 million panorama–pose pairs across 10 cities and grouped them by trajectory and capture time. At inference, the system retrieves geo-registered frames along the target trajectory. If one recording covers only part of the path, it stitches together frames from separate recordings. The resulting reference can contain abrupt viewpoint changes: it shows structures along the route, but is not a template the generator must copy frame by frame (§3.1, §3.3, Figs. 4–5).

**2. Geospatial Cross-Attention: Reading street layout across the full reference**

A building may appear several seconds later in the reference than in the target. Frame-by-frame fusion would tie the output to the reference vehicle's speed and stops. CityRAG encodes the reference video with Wan's spatiotemporal VAE and uses those latents as keys and values, with noisy target latents as queries. Geospatial Cross-Attention is initialized from copies of pretrained self-attention blocks and trained separately, letting each target frame draw on the entire reference rather than the frame at the same timestamp (§3.2, Fig. 3). The starting image is encoded separately by the VAE, padded, and concatenated channel-wise with the target latents. This existing pathway supplies the appearance to continue, instead of letting the reference decide the weather or initial state of vehicles.

**3. Camera Pose Residuals: Controlling viewpoint motion independently**

The reference shows what the street looks like; the target camera trajectory specifies how the viewpoint moves. The system takes $4\times4$ extrinsics from Earth-Centered, Earth-Fixed (ECEF) coordinates and expresses them as relative poses in meters, with the first frame at the origin. After flattening the matrices, a 1D convolution downsamples the time dimension by a factor of 4 to match the VAE, and a two-layer MLP encodes the result. Each DiT block has its own zero-initialized linear projection, which adds the pose features to that block's output. The addition starts at zero so fine-tuning initially leaves the backbone output unchanged, while individual blocks can learn different strengths of motion control (§3.2).

**4. Training on Misaligned Pairs: Reducing reliance on frame-by-frame correspondence**

To teach the model to use each condition for a different purpose, the authors pair continuous street-view captures from different times along the same path, with an average distance below 5 meters. This yields 1.3 million training panoramas. One capture provides the 73-frame target; the other supplies a geospatial reference with a random length of 61–81 frames. Both use a $65^\circ$ field of view. Differences in position, speed, and stops mean that the same building need not appear in the same frame, and weather and vehicles can also differ. To reconstruct the target, the model has reason to read buildings and roads from the reference and continue the appearance of the target's first frame. The pairs supply a learning signal for separating static and transient information without explicitly labeling either (§§3.1–3.2).

### A Worked Example
In the urban walkthrough in Fig. 5, the target viewpoint turns right by $90^\circ$ at an intersection, but the first recording continues straight. The system takes reference frames for the street after the turn from a second recording that passes through the same intersection. The reference has a discontinuity at the join, yet the generated clip follows the requested turn. Fig. 6 shows a different mismatch: the reference pauses at an intersection, so the building and fence appear at about 10 seconds in the reference but about 7 seconds in the generated clip. The examples show that reference clips need not be continuous or synchronized with the target viewpoint; they do not establish accurate reconstruction for every route (§3.3, §4.1).

### Loss & Training
Because the training trajectories mostly travel straight, the authors sample a starting yaw in $[0^\circ,360^\circ]$ and add uniformly sampled rotations of $[0^\circ,2^\circ]$ between frames, then crop the panoramas using the pose-defined viewing direction. For classifier-free guidance (CFG), they independently drop the camera pose and panorama reference conditions with 10% probability each. The paper shows that the model can still produce plausible footage when the reference is badly mismatched to the target trajectory. This shows that the remaining conditions can still guide generation, not that geographic fidelity is guaranteed without a reference (§3.2, Fig. 7).

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted across held-out neighborhoods in 8 training cities, alongside 2 entirely unseen cities (London and São Paulo), specifically filtering for challenging trajectories with camera rotations of at least $45^\circ$. Metrics include PSNR, SSIM, LPIPS, and FID against ground-truth target videos. In addition, static-masked metrics (denoted -S) isolate structural fidelity by applying Mask2Former to mask out dynamic foreground elements (vehicles and pedestrians).

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR-S ↑ | SSIM-S ↑ | LPIPS-S ↓ | FID ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TrajectoryCrafter | 11.90 | 0.403 | 0.705 | 11.92 | 0.536 | 0.548 | 55.45 |
| AnyV2V | 11.82 | 0.385 | 0.698 | 11.83 | 0.521 | 0.551 | 47.56 |
| Gen3C (V2V) | 12.34 | 0.432 | 0.677 | 12.36 | 0.538 | 0.558 | 57.13 |
| Gen3C (I2V) | 13.28 | 0.453 | 0.654 | 12.86 | 0.545 | 0.543 | 61.07 |
| **CityRAG (Ours)** | **15.03** | **0.466** | **0.504** | **15.86** | **0.560** | **0.432** | **16.55** |

Table 1 samples 10 trajectories per city, each with at least $45^\circ$ of rotation. It uses preprocessed trajectory pairs, not autoregressive rollouts or user-defined routes. For withheld London and São Paulo, PSNR, SSIM, LPIPS, and FID are 15.11, 0.461, 0.517, and 16.90, respectively. These are close to the full-test-set values but do not establish transfer to arbitrary new cities.

### Ablation Study
Ablation experiments conducted on the Honolulu split evaluate alternative trajectory conditioning formulations (left) and geospatial conditioning architectures (right):

| Trajectory Conditioning | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Geospatial Conditioning | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| Plücker Rays Concat | 13.39 | 0.432 | 0.503 | 15.51 | No Geospatial Conditioning | 14.13 | 0.479 | 0.505 | 14.04 |
| Concat MLP Output | 13.31 | 0.422 | 0.516 | 14.82 | VGGT Features + CrossAttn | 14.11 | 0.479 | 0.502 | 14.07 |
| **Residual Add (Ours)** | **16.40** | **0.486** | **0.485** | **14.50** | RGB + ControlNet Branch | 16.01 | 0.484 | 0.499 | 15.28 |
| - | - | - | - | - | **RGB Latents + CrossAttn (Ours)** | **16.40** | **0.486** | **0.485** | **14.50** |

### Key Findings
- **Static-region metrics**: In Table 1, CityRAG improves PSNR-S over Gen3C (I2V) by 3.00 dB and lowers LPIPS-S from 0.543 to 0.432. Figure 6 shows two examples of baseline difficulties during turns, not failure on every turn.
- **FID does not measure map accuracy**: Compared with AnyV2V, the best baseline by FID in Table 1, CityRAG lowers FID from 47.56 to 16.55 (about 65.2%). That indicates closer image-feature distributions, not exact geometry or artifact-free video.
- **Geospatial conditioning trades off metrics**: In the Honolulu ablation, RGB latents with cross-attention improve PSNR, SSIM, and LPIPS over no geospatial conditioning, but worsen FID slightly (14.50 versus 14.04). VGGT's PSNR is close to the no-context result (14.11 versus 14.13); this single configuration does not rule out external 3D features generally.

## Highlights & Insights
- **Misalignment supplies a learning signal**: Separate visits share street layout but may differ in traffic and lighting. This encourages the model to use the reference and first image for different purposes without establishing complete disentanglement.
- **Retrieved footage can re-anchor successive clips**: Figure 1 shows one return to the starting location after roughly a thousand frames, and Figure 5 illustrates a turn with stitched reference footage. Neither is a quantitative loop-closure test or evidence of drift-free generation on arbitrary routes.

## Limitations & Future Work
- **Inference Latency and Real-Time Limits**: Generating a 73-frame sequence (480p) requires 90 seconds (0.8 FPS) on 8 A100 GPUs and 30.5 seconds (2.4 FPS) on 8 B200 GPUs using 40-step UniPC sampling. Closing the gap toward interactive real-time driving simulation will require few-step distillation and attention caching techniques.
- **Absence of Text Prompt Control**: To preserve stability on street view datasets lacking dense descriptive annotations, text cross-attention layers were frozen with a static urban driving prompt, preventing dynamic text-guided weather or traffic event steering during navigation.
- **Data Distribution and Weather Bias**: Pre-collected street view imagery predominantly covers daytime, fair-weather conditions in major urban centers, limiting direct zero-shot simulation under heavy blizzards, dense fog, or rural off-road environments.

## Related Work & Insights
- **vs Gen3C / TrajectoryCrafter (Pose-Conditioned I2V & V2V)**: Traditional pose-guided video models either hallucinate ungrounded scenes beyond the initial field of view or rely on optical flow and homography warping that collapse under significant view changes. CityRAG combines spatial retrieval with cross-attention to inject ground-truth urban structures, maintaining geographic fidelity across large rotational viewpoints.
- **vs Block-NeRF / Mega-NeRF / 3DGS (City-Scale 3D Reconstruction)**: Classical city-scale novel view synthesis relies on deterministic reconstruction losses and multi-view photometric consistency, struggling with dynamic traffic, moving pedestrians, and fluctuating lighting conditions. CityRAG combines physical geographic grounding with powerful generative video priors, producing realistic dynamic traffic simulations while preserving static city geometry.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a pioneering spatially grounded video generation framework via external retrieval and introduces an elegant data-driven disentanglement mechanism using temporally unaligned revisitations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 10 global cities and millions of panoramas, utilizing dynamic foreground masking metrics, extensive architectural ablations, user studies, and zero-shot cross-city evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate and well-structured, with clear figures, precise problem formulations, and comprehensive appendices detailing engineering tricks, latencies, and ethical considerations.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for high-fidelity autonomous driving simulation, embodied AI robotics benchmarks, and physically grounded world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MotionGrounder: Grounded Multi-Object Motion Transfer via Diffusion Transformer](https://en.papernotes.org/NeurIPS2026/video_generation/motiongrounder_grounded_multi-object_motion_transfer_via_diffusion_transformer/)
- [\[NeurIPS 2026\] MotionGrounder: Grounded Multi-Object Motion Transfer via Diffusion Transformers](https://en.papernotes.org/NeurIPS2026/video_generation/motiongrounder_grounded_multi_object_motion_transfer_via_diffusion_transfor/)
- [\[ECCV 2026\] GeoV2V: Geometry-Grounded Video Diffusion Model for Driving Scene Generation](https://en.papernotes.org/ECCV2026/video_generation/geov2v_geometry-grounded_video_diffusion_model_for_driving_scene_generation/)
- [\[CVPR 2026\] Lighting-grounded Video Generation with Renderer-based Agent Reasoning](https://en.papernotes.org/CVPR2026/video_generation/lighting-grounded_video_generation_with_renderer-based_agent_reasoning/)
- [\[CVPR 2026\] TGT: Text-Grounded Trajectories for Locally Controlled Video Generation](../../CVPR2026/video_generation/tgt_text-grounded_trajectories_for_locally_controlled_video_generation.md)

</div>

<!-- RELATED:END -->
