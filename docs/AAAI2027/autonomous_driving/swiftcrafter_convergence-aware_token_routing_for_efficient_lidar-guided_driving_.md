---
title: >-
  [Paper Note] SwiftCrafter: Convergence-Aware Token Routing for Efficient LiDAR-Guided Driving Scene Reconstruction
description: >-
  [AAAI 2027][Autonomous Driving][LiDAR] SwiftCrafter routes tokens and reuses LiDAR features to reduce the cost of synthesizing novel views for dynamic driving scene reconstruction.
tags:
  - AAAI 2027
  - Autonomous Driving
  - LiDAR
  - Flow Matching
  - Token Routing
content_hash: 0b747e3f767b604a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/autonomous_driving/swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/autonomous_driving/swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_/) for clean math rendering, diagrams, and cross-venue search.

# SwiftCrafter: Convergence-Aware Token Routing for Efficient LiDAR-Guided Driving Scene Reconstruction

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.07278](https://arxiv.org/abs/2612.07278)  
**Area**: Autonomous Driving  
**Keywords**: driving scene reconstruction, LiDAR, flow matching, token routing, 3D Gaussian Splatting  
**Web**: [https://en.papernotes.org/AAAI2027/autonomous_driving/swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_/](https://en.papernotes.org/AAAI2027/autonomous_driving/swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_/)  

## TL;DR

SwiftCrafter skips temporarily converged tokens during flow-matching restoration, uses LiDAR to constrain the restored views, and supervises dynamic 3D Gaussian Splatting with them; on Waymo, the low-budget cached setting cuts synthesis time from 5.09 to 1.94 seconds per frame relative to the same method at full budget, but does not lead on every quality metric.

## Background & Motivation

Images collected along a single driving trajectory leave gaps in multi-view supervision for dynamic street scenes. Methods such as StreetGaussians fit the background and traffic participants separately, but moving the camera sideways or upward exposes previously occluded areas and can distort lane markings. StreetCrafter fills in additional supervisory views with video diffusion; DIFIX3D+ cuts latency with single-step image restoration, but does not allocate computation according to how badly each part of the image is corrupted.

Within one frame, the sky or flat road may already look plausible while distant text, vehicle outlines, and warped markings still need work. Applying the same denoising everywhere wastes computation and can damage intact structures, but permanently dropping a region prevents it from responding to changes in later steps. Meanwhile, a distorted rendering should not overwrite the LiDAR geometry that serves as its reference.

**Core Idea: decide at each step which tokens still need updates, constrain novel views with LiDAR that passes information only toward the restoration branch, and use the restored images to fill gaps in supervision for the dynamic 3D scene.**

## Method

### Overall Architecture

The method first fits dynamic 3D Gaussian Splatting (3DGS) to real images from the original trajectory, then renders an artifact-bearing image and a pixel-aligned LiDAR projection from the same shifted camera. Convergence-aware routing reselects active locations every sampling step, modal-decoupled attention and caching let LiDAR geometry guide the Diffusion Transformer (DiT) updates at those locations, and novel-view distillation feeds the restored images back into scene training. At deployment, the fitted 3DGS can render from a given camera and scene time without running the restoration model for every frame.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Artifact and LiDAR images<br/>from a shifted camera"] --> B["Convergence-aware routing"]
    B --> C["Modal-decoupled<br/>attention and caching"]
    C -->|Next sampling step| B
    C -->|Decode final step| D["Restored novel views"]
    D -->|Training supervision only| E["Novel-view distillation"]
    F["Original-trajectory captures"] -->|Training supervision only| E
    E --> G["Dynamic 3DGS and rendering"]
```

### Key Designs

**1. Convergence-aware routing: freeze a location for one sampling step only**

Restoration starts from the artifact image latent, not from pure Gaussian noise. The router concatenates the current artifact latent token at each location with a shared timestep embedding and uses a lightweight two-layer bottleneck MLP to predict skip and keep probabilities. The local feature represents remaining distortion, while the timestep tells the router how far integration has progressed. The router need not compute dense DiT velocities before deciding where to skip. It learns the decision; it does not apply a provable convergence criterion or a fixed budget per semantic region.

The step update can be written equivalently to Eq. (4), where the velocity at location $j$ is computed only if the binary mask $m_{t,j}$ is 1:

$$
z_{t+\Delta t,j}=z_{t,j}+\Delta t\,m_{t,j}v_{t,j}.
$$

When the mask is 0, the token stays in place and its velocity is treated as zero. The router still reads that retained state at the next step, so the location can reactivate. Inference actually filters inactive artifact tokens and their corresponding LiDAR positions rather than multiplying dense DiT outputs by zero. Keeping the full state but shortening the current active sequence makes skipping both reversible and computationally useful.

**2. Modal-decoupled attention and caching: let geometry guide restoration without being overwritten**

Before projection, the method splits the LiDAR point cloud into background and individual traffic participants using annotated boxes. Background points are aggregated in a shared world frame over a short temporal window; actor point clouds come from the full sequence and are transformed back into the scene using the boxes at the current time. Rasterizing and compositing the two parts in the target camera plane produces sparse geometric cues aligned with the artifact image. The projection is not a complete RGB image, but provides spatial references for curbs, lane boundaries, and vehicle outlines.

After a variational autoencoder (VAE) encodes the two images, modal-decoupled attention (MDA) lets artifact queries read both artifact and LiDAR keys and values, while LiDAR queries read only their own modality. The model starts from FLUX.1-schnell: a LiDAR LoRA adapts sensor conditioning and cross-modal interactions, and a Denoise LoRA learns the mapping from artifact to clean latents. Because the LiDAR branch does not read the evolving artifact tokens, Figure 3 shows relatively high cross-step cosine similarity in its representations. Inference can precompute LiDAR key-value pairs and reuse cached entries at active positions. The rationale is empirical stability, not exact equivalence across steps and active sets; the results show a quality cost.

**3. Novel-view distillation: turn repaired 2D images into 3D training supervision**

Background Gaussians live in world coordinates, while each moving participant has a separate set in local coordinates. Before rendering, the actor Gaussians are moved into the world frame using their rigid pose at the target time, then alpha-composited with the background in depth order. The Gaussians are first trained on original-trajectory captures only. Once the representation stabilizes, the method renders laterally or upward-shifted trajectories. SwiftCrafter restores this batch of views, producing supervisory images rather than new Gaussian parameters.

Later training mixes real captures from the original trajectory with restored views. The former keep the model anchored to observations; the latter constrain the same Gaussians from new projection directions. Appendix B.2 samples novel views in one round in the reported experiments. The main text allows repetition, but does not verify its benefit here. This distinction also prevents confusing the restoration model's seconds per frame with rendering speed for the final scene.

### Loss & Training

Flow matching trains the restoration model to regress the latent velocity from artifact to ground truth, with reference direction $z_{\mathrm{gt}}-z_{\mathrm{art}}$. Training samples hard gates via straight-through Gumbel-Softmax and uses a continuous approximation in back-propagation. Sequence lengths remain fixed within a batch, but the attention Softmax excludes skipped keys from both numerator and denominator, preventing even zero-valued tokens from taking normalization mass. The cost loss penalizes squared deviation of the estimated adaptive-to-dense FLOP ratio from target $\alpha$, with default weight 1.0. The paper calls $\alpha=0.3$ an approximately 30% sparsity setting, but the loss targets a compute ratio rather than enforcing a fixed 30% token drop rate.

Appendix B.2 specifies Adam with learning rate $10^{-5}$, batch size 16, and LoRA rank 4. Fine-tuning uses all tokens for 10,000 steps before adding the router for another 40,000 steps. The restoration model trains on 8 A100 GPUs at 512 × 512 and generates images at 1024 × 576 in 8 steps. For 3DGS, novel views are sampled at iteration 7,000 and training runs to iteration 30,000; later iterations use novel-view supervision with probability 0.4.

Both reconstruction objectives include L1, SSIM, LPIPS, and sky-mask and moving-object constraints. The novel-view loss is scaled by 0.2, and its SSIM weight is 0.1 versus 0.2 on the original trajectory. The weights on L1 and LPIPS are 1.0 for both. Synthetic views thus supply additional constraints rather than receiving equal weight with real captures.

## Key Experimental Results

### Main Results

The restoration model trains on 100 sequences and 5,000 frames from Waymo Open Dataset and nuScenes. The test selection contains 15 Waymo, 10 nuScenes, and 5 PandaSet sequences. Half the original-trajectory images are uniformly held out for PSNR and LPIPS. Shifted trajectories lack paired ground truth, so FID measures image distribution differences rather than geometric error directly.

The excerpt from Table 1 uses FID for a 2 m lateral shift; both SwiftCrafter variants are ×0.3. The authors reproduce OminiControl under the same settings.

| Dataset | Method | Original-trajectory PSNR ↑ | Original-trajectory LPIPS ↓ | FID at 2 m lateral shift ↓ |
|---|---|---:|---:|---:|
| Waymo | OminiControl | 32.42 | 0.063 | 49.16 |
| Waymo | SwiftCrafter (no cache) | 32.64 | 0.060 | 48.25 |
| Waymo | SwiftCrafter (cached) | 32.05 | 0.062 | 49.02 |
| nuScenes | SwiftCrafter (no cache) | 29.71 | 0.064 | 54.72 |
| nuScenes | SwiftCrafter (cached) | 29.26 | 0.066 | 56.83 |
| PandaSet | SwiftCrafter (no cache) | 29.39 | 0.076 | 57.35 |
| PandaSet | SwiftCrafter (cached) | 28.82 | 0.082 | 58.47 |

### Ablation Study

The Waymo latency in Table 2 is synthesis time averaged over 500 samples on one A100, not end-to-end scene reconstruction time. The table retains the paper's budget labels.

| Config | Original-trajectory PSNR ↑ | FID at 1.5 m upward shift ↓ | FLOPs ↓ | Seconds/frame ↓ |
|---|---:|---:|---:|---:|
| SwiftCrafter ×1.0 | 32.08 | 46.74 | 23.25T | 5.09 |
| SwiftCrafter ×0.5 | 32.46 | 45.98 | 12.47T | 2.96 |
| SwiftCrafter ×0.3 | 32.05 | 47.04 | 8.54T | 1.94 |
| SwiftCrafter ×0.3 (no cache) | 32.64 | 45.22 | 14.52T | 3.31 |
| DIFIX | 29.13 | 63.19 | 2.15T | 1.04 |

### Key Findings

- On Waymo, Table 2's cached ×0.3 setting takes 1.94 seconds per frame versus 5.09 at ×1.0, but FID for the 1.5 m upward shift rises from 46.74 to 47.04.
- Disabling caching at ×0.3 brings upward-shift FID to 45.22 while raising latency to 3.31 seconds per frame. The ×0.5 setting has better FID at this shift than ×1.0, which supports allocating computation by location but not the claims that lower budgets are always better or that SwiftCrafter is faster than DIFIX.
- With routing disabled in Table 3, caching with MDA cuts attention operations from 6.91T to 5.05T and raises upward-shift FID from 45.10 to 46.74; without MDA, the corresponding FID rises from 45.29 to 48.59. Table 4 also disables routing: the two dedicated LoRAs together outperform the shared Union LoRA (upward-shift FID 46.74 versus 48.24). Table 2 reports a 3 m lateral-shift FID of 61.62 for ×1.0, whereas Table 3's cached MDA row gives 61.52. The paper does not explain the difference, so the values are reported as printed in their respective tables.

## Highlights & Insights

- Skipping means omitting a single velocity update, not deleting a token from the whole trajectory. Other iterative image restoration tasks could similarly separate maintenance of the full state from selection of locations to compute at the current step.
- One-way attention protects geometric conditioning and stabilizes features for caching. For other iterative models with fixed sensor conditions, cross-step feature similarity and the quality gap with and without caching can help establish whether reuse is appropriate.

## Limitations & Future Work

- Novel-view FID does not directly test geometry, structures behind occlusions, or temporal consistency. Future work could measure these separately with synchronized camera ground truth. The text cache includes Appendices B and C and figure captions, but no image pixels, so qualitative conclusions here are limited to the authors' descriptions.
- The LiDAR prior relies on calibration, point cloud coverage, and actor annotations. The reported results do not establish the same gains under greater miscalibration or sparser observations. Missing sensor data and projection misalignment could be ablated jointly with the routing budget.
- Table 2 supports speed and FLOP comparisons, not a quantitative peak-memory claim. Appendix B.2 first lists 8 A100s for restoration training and later describes training and evaluation on one A100. The note uses the former for restoration training and the explicit one-GPU conditions of Table 2 for timing, without inferring the total training cost.

## Related Work & Insights

- **vs StreetGaussians**: SwiftCrafter retains the decomposition into static background and moving participants. It changes the range of cameras covered by supervision, not the underlying Gaussian representation.
- **vs StreetCrafter**: StreetCrafter uses controllable video diffusion to supply novel views; SwiftCrafter reduces cost with per-frame, per-location iterative restoration. The aggregate metrics in Table 1 do not replace a comparison of video temporal consistency.
- **vs DIFIX3D+ / LidarPainter**: Single-step restoration avoids repeated sampling; SwiftCrafter retains iterative refinement but updates only active locations. DIFIX remains faster in the same Waymo ablation table.

## Rating

- Novelty: 4/5. Reversible stepwise routing and one-way geometric conditioning address a practical cost of street-scene restoration.
- Experimental Thoroughness: 4/5. The study covers three datasets and several ablations but does not directly measure geometric error or temporal consistency.
- Writing Quality: 3/5. The data flow is clear, but the sparsity terminology and some table and hardware details require careful distinction.
- Value: 4/5. The paper shows how novel-view augmentation can support dynamic scene reconstruction under a measurable per-frame budget.
