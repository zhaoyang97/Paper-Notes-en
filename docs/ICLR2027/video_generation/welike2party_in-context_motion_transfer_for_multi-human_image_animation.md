---
title: >-
  [Paper Note] WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation
description: >-
  [ICLR 2027][Video Generation][Multi-Human Image Animation] WeLike2Party transfers multi-person motion directly from driving videos via in-context DiT conditioning, Reference Asymmetric RoPE Conditioning, Identity Binding Supervision, and the 14.4K-pair MotionTwin dataset without inference-time pose or mask extraction.
tags:
  - ICLR 2027
  - Video Generation
  - Multi-Human Image Animation
  - In-Context Motion Transfer
  - Video Diffusion Transformer
date: 2026-12-19
content_hash: 35af76c033c8a74e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/) for clean math rendering, diagrams, and cross-venue search.

# WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation

**Conference**: ICLR 2027  
**arXiv**: [2609.36937](https://arxiv.org/abs/2609.36937)  
**OpenReview**: [https://openreview.net/forum?id=Na7wmY7P95](https://openreview.net/forum?id=Na7wmY7P95)  
**Area**: Video Generation  
**Keywords**: Multi-Human Image Animation, In-Context Motion Transfer, Video Diffusion Transformer, Identity Binding Supervision, RoPE  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/](https://en.papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/)  

## TL;DR
WeLike2Party (WL2P) is a multi-human image animation framework that conditions a video diffusion transformer directly on a reference image and a driving video without inference-time pose or mesh estimation, combining Reference Asymmetric RoPE Conditioning (RARC), Identity Binding Supervision (IBS), and a 14.4K-pair cross-identity synthetic dataset (MotionTwin) to substantially improve per-subject visual fidelity and identity-motion binding under heavy occlusion.

## Background & Motivation
Human image animation transfers motion from a driving video onto subjects in a reference image while preserving each subject's appearance and identity. Most existing pipelines—such as Animate Anyone, MagicAnimate, MimicMotion, Champ, and MultiAnimate—extract explicit motion proxies like 2D skeletons or 3D parametric body meshes using off-the-shelf estimators so that appearance and motion can be paired self-supervised from the same video. In multi-person interactions, however, this intermediate representation becomes a fragile bottleneck: when subjects overlap or cross paths, 2D pose estimators drop or misassign joints, 3D mesh trackers suffer cross-frame identity switches, and compact skeletons discard fine interaction geometry, propagating estimator errors directly into visual artifacts, merged figures, or swapped identities.

To bypass explicit pose estimation, recent works such as Wan-Animate 2, SCAIL-2, and DreamActor-M2 feed driving videos directly into a diffusion transformer (DiT) as in-context visual conditions. Yet this paradigm faces two coupled barriers. First, paired cross-identity videos that share identical multi-person motion and camera trajectories while differing in identity and scene are nearly impossible to capture in the real world; prior approaches synthesize training pairs with pose-driven animation models, inheriting the very estimation errors they aim to avoid. Second, naive in-context token concatenation loses fine per-subject details such as faces and fingers under VAE downsampling, and standard flow-matching loss never specifies which reference identity belongs to which target trajectory—leading to identity drift under occlusion or forcing methods like SCAIL-2 to require per-subject masks at inference.

This paper tackles both barriers simultaneously: on the data side, Unreal Engine 5 retargets identical 3D multi-human motions onto distinct avatars and environments to produce tightly synchronized cross-identity pairs with exact instance masks; on the model side, only the self-attention layers of a pretrained I2V DiT are tuned while keeping high-resolution reference tokens inside the pretrained positional range and supervising attention assignment strictly during training. **Core idea: build the large-scale synchronized cross-identity synthetic dataset MotionTwin to train pose-free in-context video conditioning, paired with Reference Asymmetric RoPE Conditioning (RARC) for fine-detail preservation and training-only Identity Binding Supervision (IBS) for occlusion-robust identity-motion binding with zero extra inference inputs.**

## Method

### Overall Architecture
WeLike2Party (WL2P) builds on the open-source image-to-video diffusion transformer Wan2.1-I2V-14B and spans offline cross-identity data curation and online in-context denoising. During data preparation, the MotionTwin pipeline renders each filtered SMPL-X motion sequence and camera trajectory into two distinct appearance and body-shape variants—forming the driving and target videos—together with a canonical standing reference image and per-subject instance masks. During generation, the reference image, noisy target video, and driving video are encoded by a frozen 3D VAE and concatenated into a single token sequence for full self-attention inside the DiT without architectural modifications; the reference image is encoded at a higher resolution whose spatial RoPE coordinates are rescaled by RARC into the target grid range, while IBS applies mask-guided attention supervision at high-noise training steps so that inference requires neither external pose estimators nor per-subject binding masks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public 3D Motion Corpora<br/>AMASS / Inter-X / GDance, etc."] --> B["MotionTwin Cross-Identity Dataset Construction<br/>Motion filtering + UE5 dual rendering + instance masks"]
    B -->|Driving video / Reference image / Noisy target| C["Pose-Free In-Context Video Conditioning<br/>3D VAE encoding + mask channel + sequence concat"]
    C --> D["Reference Asymmetric RoPE Conditioning (RARC)<br/>High-res reference encoding + fractional spatial RoPE"]
    D --> E["DiT Self-Attention Denoising<br/>Wan2.1-I2V-14B with self-attention-only fine-tuning"]
    B -->|Training-only per-subject instance masks| F["Identity Binding Supervision (IBS)<br/>High-noise target-to-reference attention supervision"]
    E --> F
    E -->|Zero extra inference conditions| G["High-Fidelity Multi-Human Animated Video"]
```

### Key Designs

**1. MotionTwin Cross-Identity Dataset Construction: solving the lack of synchronized cross-identity multi-human video pairs**

Training direct video-to-video motion transfer requires paired driving and target videos that share exact subject poses and camera trajectories while depicting different identities, clothing, body builds, and backgrounds—correspondence that cannot be reliably recorded in real life. MotionTwin aggregates single- and multi-person (2–7 subjects) 3D motions from eight public corpora (AMASS, Inter-X, DD100, CoMPaS3D, CHI3D, Harmony4D, Hi4D, and GDance), standardizes them into 30 fps SMPL-X sequences, and applies an automatic quality filter: it discards static segments with mean per-DoF frame variation below $10^{-3}$ radians, rejects rotation glitches exceeding $60^\circ$ per-frame geodesic angular velocity, trims horizontal root trajectories to stay within 8 m for a static camera view, and removes multi-person clips whose distance-field mesh penetration depth exceeds 4 cm.

Each surviving clip is rendered twice in Unreal Engine 5.3 using BEDLAM / BEDLAM 2.0 human assets and 357 Poly Haven HDRI environments with non-overlapping identity assets. Crucially, SMPL-X body-shape coefficients are symmetrically perturbed between the two variants so paired subjects differ in height and build, teaching the model to transfer motion across mismatched body proportions at inference. Because occlusion can hide subjects in the first frame of a multi-person clip, the reference image is rendered separately with subjects placed side by side in their initial target-frame ordering, while Blender rasterizes exact per-subject instance masks under the same camera geometry. In total, MotionTwin provides 14,427 cross-identity pairs (28.9K photorealistic 1080p videos, 84.3 hours; 8,270 single-person and 6,157 multi-person pairs) and 12.3K multi-person reference images with ground-truth instance correspondence.

**2. Pose-Free In-Context Video Conditioning: bypassing skeleton and mesh estimation errors via unified sequence concatenation**

Explicit motion estimators inject missing joints, tracking switches, and geometric loss into multi-person animation before synthesis even starts. WL2P reuses the native image-conditioning stream of Wan2.1-I2V-14B with zero extra control branches: the frozen 3D VAE independently encodes the reference image, driving video, and target video into latents, and the pretrained binary conditioning mask channel marks observed conditions versus generation targets—assigning clean latents with an all-ones mask to the reference image and driving video, and the noisy latent, all-zeros mask, and zero-frame latent to the target video.

All three segments pass through the shared PatchEmbed layer and are concatenated along the sequence axis as $[\mathbf{X}_{\mathrm{ref}}; \mathbf{X}_{\mathrm{tgt}}; \mathbf{X}_{\mathrm{drv}}]$. Full self-attention allows every target token to attend directly to every reference and driving token, preserving subtle body contact, occlusion cues, and visual motion dynamics that compact skeletons discard, while adhering to the backbone's pretrained masking convention for stable adaptation.

**3. Reference Asymmetric RoPE Conditioning (RARC): preserving fine-grained appearance details without positional extrapolation**

Spatial 8x downsampling in the 3D VAE followed by 2x2 patchification (16 pixels per token) leaves very few tokens per subject in multi-person frames, blurring facial features and fingers. Simply encoding the reference image at a higher resolution (720-pixel short side) while keeping video resolution fixed causes a subtle failure: assigning native integer 3D-RoPE indices to the denser reference grid pushes reference tokens outside the spatial coordinate range seen during DiT pretraining, disrupting spatial localization and producing merged fingers or repetitive artifacts.

RARC resolves this mismatch without adding parameters by rescaling the spatial RoPE coordinates of the denser reference grid ($h_r \times w_r$) into the exact coordinate span of the target and driving video grid ($h \times w$):

$$
\tilde{p}^{h}_{i} = i\,\frac{h}{h_{r}}, \qquad \tilde{p}^{w}_{j} = j\,\frac{w}{w_{r}}
$$

Pretrained rotary matrices are then evaluated directly at these fractional spatial coordinates. Because both grids share a common coordinate frame, relative displacements between target tokens and high-resolution reference tokens remain strictly in-distribution, enabling self-attention to accurately retrieve fine facial identity, clothing textures, and articulated fingers.

**4. Identity Binding Supervision (IBS): enforcing occlusion-robust identity-motion correspondence during training only**

Standard flow matching supervises global velocity prediction without specifying which reference identity corresponds to each moving subject, causing identity blending or swaps when people cross paths. On multi-person training pairs, IBS downsamples MotionTwin's per-subject instance masks onto the reference and target token grids (16x16 pixels per token) and labels a token with its dominant subject only when that subject covers at least a fraction $\gamma = 0.7$ of the region, automatically excluding background, boundary, and ambiguous occluded tokens to form labeled target queries $\mathcal{Q}$ and labeled reference keys $\mathcal{K}$.

Using post-RoPE queries and keys in each supervised block $l$ and head $m$, IBS normalizes attention **solely across the labeled reference tokens $\mathcal{K}$**, sums the probability mass $\mu^{l,m}_{u}$ landing on the same-identity reference tokens $\mathcal{K}_{\ell(u)}$, and maximizes its coverage-weighted log-likelihood:

$$
\mathcal{L}_{\mathrm{IBS}} = -\frac{1}{|\mathcal{B}|\,M\,|\mathcal{Q}|}\sum_{l \in \mathcal{B}}\sum_{m=1}^{M}\sum_{u \in \mathcal{Q}} c(u)\,\log \mu^{l,m}_{u}
$$

Restricting softmax normalization to reference tokens is deliberate: it governs how attention is partitioned across competing identities without inflating overall reliance on the reference image or demanding pixel-level spatial alignment. Because coarse subject layouts form early in reverse diffusion, IBS is applied only at high-noise timesteps $\tau \ge 0.6$ (top 40% of the noise schedule), adding zero parameters and zero inference overhead.

### Loss & Training
The overall training objective linearly combines flow-matching velocity prediction with the auxiliary identity binding loss:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \beta\,\mathcal{L}_{\mathrm{IBS}}
$$

with $\beta = 0.05$, label coverage threshold $\gamma = 0.7$, and at most 256 labeled target tokens sampled per subject for query efficiency. Built on Wan2.1-I2V-14B (40 transformer blocks, 16.39B parameters), training freezes all modules except the self-attention Q/K/V/O projections across all 40 blocks (4.20B trainable parameters, 25.6%). Optimization runs for 34K steps on 4 NVIDIA B200 GPUs with BF16 mixed precision, DeepSpeed ZeRO Stage 2, AdamW (constant learning rate $1 \times 10^{-5}$, weight decay 0.01, no warmup, gradient clipping 1.0, effective batch size 4). Training uses 81-frame $640 \times 352$ driving/target clips and a 720p-short-side reference image; inference generates 81-frame $832 \times 480$ clips using a fixed text prompt with text-only CFG scale 5.0 (shared reference and driving conditions across branches), taking 6.5 minutes per clip on one B200 GPU.

## Key Experimental Results

### Main Results
WL2P is evaluated against recent open-source animation baselines on MotionTwin-Bench (300 held-out cross-identity pairs measuring full-frame fidelity, masked subject fidelity, and Identity Assignment Accuracy $\mathrm{IAA}$ / occlusion-only $\mathrm{IAA}_{\mathrm{cross}}$ via optimal 27D color-signature matching) and on 161 real-world internet image-video pairs (VBench, VBench++, and a 20-participant MTurk blind ranking study converted to 1–5 preference scores).

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ | IAA ↑ | $\mathrm{IAA}_{\mathrm{cross}}$ ↑ |
|--------|--------|--------|---------|-------|---------|---------|----------|-------|-----------------------------------|
| MultiAnimate | 20.22 | 0.7112 | 0.3283 | 226.61 | 18.41 | 0.7326 | 0.2029 | 0.8360 | 0.8192 |
| Wan-Animate 2 | 17.18 | 0.5957 | 0.4609 | 277.51 | 15.91 | 0.6786 | 0.2969 | 0.6035 | 0.5955 |
| SCAIL | 17.42 | 0.5681 | 0.3856 | 164.33 | 18.11 | 0.7192 | 0.2188 | 0.8514 | 0.8422 |
| SCAIL-2 | 17.68 | 0.5775 | 0.3659 | 120.75 | 17.55 | 0.7097 | 0.2334 | 0.8406 | 0.8335 |
| **WeLike2Party (Ours)** | **25.14** | **0.7939** | **0.1123** | **35.51** | **25.38** | **0.8685** | **0.0691** | **0.9569** | **0.9496** |

| Method | V-Quality ↑ | F-Quality ↑ | I2V-Quality ↑ | Id-Motion Bind ↑ | Id Preserve ↑ | Visual Quality ↑ |
|--------|-------------|-------------|---------------|------------------|---------------|------------------|
| MultiAnimate | 79.99 | 81.40 | 85.62 | 2.575 ± 1.324 | 2.355 ± 1.435 | 2.480 ± 1.317 |
| Wan-Animate 2 | 81.58 | 83.09 | 87.61 | 2.385 ± 1.188 | 2.558 ± 1.086 | 2.430 ± 1.174 |
| SCAIL | 82.84 | 83.61 | 85.91 | 3.153 ± 1.473 | 3.338 ± 1.408 | 3.205 ± 1.431 |
| SCAIL-2 | 82.70 | 84.13 | 88.41 | 2.845 ± 1.212 | 2.728 ± 1.224 | 2.860 ± 1.253 |
| **WeLike2Party (Ours)** | **83.26** | **84.63** | **88.73** | **4.043 ± 1.235** | **4.022 ± 1.206** | **4.025 ± 1.258** |

### Ablation Study
Component ablations on MotionTwin-Bench isolate RARC, naive high-resolution reference encoding with native integer RoPE (`Base + HR ref.`), and IBS:

| Config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ | IAA ↑ | $\mathrm{IAA}_{\mathrm{cross}}$ ↑ | Note |
|--------|--------|--------|---------|-------|---------|---------|----------|-------|-----------------------------------|------|
| Base | 22.47 | 0.7022 | 0.1542 | 48.81 | 22.92 | 0.8122 | 0.1232 | 0.8982 | 0.8891 | Vanilla in-context baseline |
| Base + HR ref. | 22.50 | 0.6655 | 0.1395 | 46.21 | 23.55 | 0.8396 | 0.0947 | 0.8969 | 0.8900 | High-res ref. with native RoPE; SSIM drops |
| Base + RARC | 23.61 | 0.7090 | 0.1264 | 44.07 | 24.21 | 0.8487 | 0.0851 | 0.9241 | 0.9171 | Fractional RoPE boosts detail and binding |
| Base + IBS | 24.49 | 0.7419 | 0.1156 | 36.55 | 24.70 | 0.8581 | 0.0772 | 0.9303 | 0.9210 | Attention supervision cuts FVD and drift |
| **Full (Ours)** | **25.14** | **0.7939** | **0.1123** | **35.51** | **25.38** | **0.8685** | **0.0691** | **0.9569** | **0.9496** | RARC + IBS complement each other best |

### Key Findings
- **Synchronized synthetic pairing alone creates a strong baseline**: Even the vanilla in-context baseline (`Base`) trained on MotionTwin surpasses all external baselines on FVD (48.81) and $\mathrm{IAA}_{\mathrm{cross}}$ (0.8891), showing that exact cross-identity supervision enables emergent subject correspondence without explicit poses.
- **High-resolution references require RARC to avoid positional shift**: Increasing reference resolution with native integer RoPE (`Base + HR ref.`) drops full-frame SSIM from 0.7022 to 0.6655 and merges fingers qualitatively; rescaling coordinates via RARC raises mPSNR by +1.29 dB and lowers mLPIPS from 0.1232 to 0.0851, confirming that in-distribution positional alignment drives the gain.
- **IBS and RARC are strongly complementary**: Adding IBS alone reduces FVD from 48.81 to 36.55 and lifts $\mathrm{IAA}_{\mathrm{cross}}$ to 0.9210; combining both pushes SSIM to 0.7939 and $\mathrm{IAA}_{\mathrm{cross}}$ to 0.9496, demonstrating that sharper reference retrieval (RARC) and cleaner subject routing (IBS) reinforce one another.
- **Single-person performance remains strong**: On the single-person subsets (75 MotionTwin-Bench windows and 36 real-world clips in Appendix D), WL2P achieves the best synthetic FVD (147.70) and PSNR (22.328) even over dedicated single-person models (Wan-Animate-14B and SteadyDancer), while leading real-world V-Quality (83.41) and F-Quality (85.09) and ranking second to SteadyDancer on I2V-Quality (90.15 vs. 94.67).

## Highlights & Insights
- **Zero-parameter multi-resolution alignment via fractional RoPE**: RARC requires no architectural changes or cross-scale adapters—linearly mapping high-resolution reference coordinates into the target grid's RoPE span preserves pretrained spatial priors while injecting sharp facial and hand details, a technique readily transferable to any 3D-RoPE DiT conditioned on high-res reference images.
- **Shifting per-subject masks from inference input to training-time attention supervision**: Unlike SCAIL-2 and MultiAnimate, which rely on external SAM3 masks at test time, IBS constrains reference-only attention normalization during high-noise training steps, eliminating inference mask dependencies, mask-error propagation, and extra test-time compute.
- **Graphics-based cross-identity pairing breaks the pose-synthesis ceiling**: Prior pose-free animation methods trained on pairs synthesized by pose-driven models inherit upstream pose artifacts; MotionTwin retargets SMPL-X motions in UE5 across distinct avatars and perturbed body shapes, guaranteeing ground-truth motion geometry while providing free per-subject instance masks.

## Limitations & Future Work
- **Per-person pixel budget at fixed output resolution**: As more subjects occupy a fixed 480p frame, each individual receives fewer pixels, which can still degrade fine facial identity under fast motion; incorporating subject-specific face embeddings is a natural next step.
- **High inference latency**: Generating an 81-frame 480p clip takes 6.5 minutes on a single NVIDIA B200 GPU due to quadratic self-attention over concatenated reference, target, and driving tokens, making efficient attention or step distillation necessary for interactive applications.
- **Synthetic-to-real evaluation gap and IAA scope**: The largest quantitative margins (PSNR, SSIM, FVD) are measured on MotionTwin-Bench, which shares the training rendering pipeline, whereas real-world VBench margins are narrower; moreover, IAA relies on 27D color histograms with exhaustive permutation matching for $P \le 4$, which may lose discriminative power when subjects wear similar outfits or groups exceed four people.
- **Coupled camera and human motion**: Multi-person MotionTwin sequences use static cameras and couple camera trajectory to the driving video; extending MotionTwin with independent camera and subject motion control would unlock disentangled viewpoint-and-motion animation.

## Related Work & Insights
- **vs SCAIL / SCAIL-2**: SCAIL uses 3D-consistent pose representations that remain prone to identity swaps under occlusion, while SCAIL-2 adopts in-context conditioning but trains on pose-synthesized pairs and requires SAM3 per-subject masks at inference. WL2P replaces pose-synthesized data with UE5-synchronized pairs and moves mask usage strictly into training via IBS, outperforming both on occlusion binding and user preference.
- **vs Wan-Animate 2**: Wan-Animate 2 also conditions directly on driving videos, but lacks an explicit identity-binding mechanism and frequently merges or drops subjects in multi-person scenes ($\mathrm{IAA}_{\mathrm{cross}}$ of 0.5955 on MotionTwin-Bench). Adding MotionTwin, RARC, and IBS on a comparable Wan2.1-I2V-14B backbone lifts $\mathrm{IAA}_{\mathrm{cross}}$ to 0.9496.
- **vs MultiAnimate**: MultiAnimate is a pose-guided multi-character animation framework relying on external pose estimators and SAM3 masks, and tends to leak driving subjects' body proportions and hairstyles onto reference subjects. WL2P eliminates explicit pose extraction and introduces body-shape perturbation in training, preserving reference proportions and appearance much more faithfully.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines fractional-RoPE high-resolution reference conditioning (RARC), training-only attention binding supervision (IBS), and a large-scale UE5 cross-identity dataset to directly address multi-human occlusion failure modes.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers a 300-pair synthetic benchmark, 161 real-world pairs, a 20-participant MTurk blind study, component ablations, and single-person comparisons, with only minor gaps in real-world occlusion-specific binding metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, restrained and well-placed equations, and thorough documentation of dataset curation and training hyperparameters.
- Value: ⭐⭐⭐⭐☆ The mask-free inference paradigm, portable RARC trick, and planned release of MotionTwin offer high practical and research value for controllable video generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] Multi-identity Human Image Animation with Structural Video Diffusion](../../ICCV2025/video_generation/multi-identity_human_image_animation_with_structural_video_diffusion.md)
- [\[CVPR 2026\] Let Your Image Move with Your Motion! – Implicit Multi-Object Multi-Motion Transfer](../../CVPR2026/video_generation/let_your_image_move_with_your_motion_--_implicit_multi-object_multi-motion_trans.md)
- [\[CVPR 2026\] One-to-All Animation: Alignment-Free Character Animation and Image Pose Transfer](../../CVPR2026/video_generation/one-to-all_animation_alignment-free_character_animation_and_image_pose_transfer.md)
- [\[ICLR 2027\] The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation](the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video.md)
- [\[ICLR 2027\] Parallel Decoding Distillation for Fast Image and Video Generation](parallel_decoding_distillation_for_fast_image_and_video_generation.md)

</div>

<!-- RELATED:END -->
