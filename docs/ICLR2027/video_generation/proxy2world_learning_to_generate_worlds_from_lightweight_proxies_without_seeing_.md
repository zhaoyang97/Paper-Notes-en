---
title: >-
  [Paper Note] Proxy2World: Learning to Generate Worlds from Lightweight Proxies without Seeing Them
description: >-
  [ICLR 2027][Video Generation][World Models] Proxy2World trains a shared DiT on ordinary posed RGBD videos via cross-modal flow matching and uses proxy-camera hybrid denoising to turn coarse scene proxies into detailed worlds without paired proxy-video data.
tags:
  - ICLR 2027
  - Video Generation
  - World Models
  - Cross-Modal Flow Matching
  - Camera-Controlled Video Generation
date: 2026-12-19
content_hash: eccb25a2aa0b5f38
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_/) for clean math rendering, diagrams, and cross-venue search.

# Proxy2World: Learning to Generate Worlds from Lightweight Proxies without Seeing Them

**Conference**: ICLR 2027  
**arXiv**: [2609.35023](https://arxiv.org/abs/2609.35023)  
**OpenReview**: [https://openreview.net/forum?id=O7c0HJVxh3](https://openreview.net/forum?id=O7c0HJVxh3)  
**Paper**: [Project Page](https://dumdumgura.github.io/proxy2world/)  
**Area**: Video Generation  
**Keywords**: World Models, Lightweight Scene Proxies, Cross-Modal Flow Matching, Hybrid Denoising, Camera-Controlled Video Generation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_/](https://en.papernotes.org/ICLR2027/video_generation/proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_/)  

## TL;DR
Proxy2World trains a single video DiT on ordinary posed RGBD clips via cross-modal flow matching to jointly master depth-conditioned RGB synthesis and joint RGBD generation, then composes both modes at inference through proxy-camera hybrid denoising to turn coarse scene proxies into visually rich, structure-aligned worlds without paired proxy-video training data—ranking first in human preference with a 77.96% refinement win rate on ProxyBench.

## Background & Motivation
Building interactive worlds that creators can direct is a central goal across gaming, filmmaking, and embodied AI simulation. Existing controllable video generators split spatial control into two camps. Camera-controlled models such as CameraCtrl, SCoPE, and GEN3C steer viewpoint changes through pose embeddings, ray encodings, or 3D scene caches, yet a camera trajectory alone cannot prescribe scene layout or object interactions. Geometry-conditioned generators such as VACE, Cosmos-Transfer1, and DAR incorporate depth maps or G-buffers for spatial grounding, while joint RGBD world models like FantasyWorld and Gen3R couple appearance with geometric prediction.

When a creator wants to direct a world using a lightweight scene proxy—composed of low-poly meshes, simple geometric primitives, or incomplete blockouts—two tightly coupled obstacles emerge. First, a proxy reflects a designer's subjective abstraction of which objects to keep, how heavily to simplify them, and what background geometry to omit, making large-scale paired proxy-to-video supervision difficult to automate (limiting paired coarse-to-real approaches such as Coarse2Real). Second, strict structural adherence clashes with geometric refinement: locking generation tightly to coarse proxy depth reproduces blocky silhouettes and distorted character proportions, whereas relaxing geometric control causes the model to drift away from the intended layout and scripted motion.

Proxy2World sidesteps paired proxy supervision by exploiting two complementary capabilities already learnable from ordinary posed RGBD videos: following depth as a rigid structural cue and evolving geometry jointly with appearance. **Core idea: jointly train depth-conditioned RGB generation and joint RGBD generation in a shared DiT via cross-modal flow matching on metric-aligned RGBD videos, then run two-stage proxy-camera hybrid denoising at inference—using fixed proxy depth in early high-noise steps to anchor layout and motion before noising the proxy depth and switching to joint RGBD refinement under continuous camera-grid guidance.**

## Method

### Overall Architecture
Given a lightweight scene proxy rendered into a proxy depth sequence, a target camera trajectory, a text prompt, and an optional spatially aligned reference first frame, Proxy2World synthesizes a realistic RGB video (together with refined metric depth) that honors the proxy's layout and dynamics while enriching coarse shapes and visual details. During training, the model never sees authored proxies; it learns two generation modes from ordinary posed RGBD clips. At inference, a single scalar refinement ratio $\tau$ stitches both modes into one denoising trajectory while retaining camera-grid conditioning throughout.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Scene Proxy / Posed RGBD Video<br/>+ Camera Trajectory + Text & Ref Frame"] --> B["Metric-Aligned Proxy & Camera Representation<br/>Camera Grid + DA3 Scale Alignment + False-Color Depth"]
    B --> C["Cross-Modal Flow Matching Joint Learning<br/>Shared DiT for Depth-to-RGB & Joint RGBD"]
    C -->|Inference switch at t_s| D["Proxy-Camera Hybrid Denoising<br/>Early Proxy Grounding → Late Joint RGBD Refinement"]
    D --> E["Output: Structure-Aligned, Detailed RGBD Video"]
```

### Key Designs

**1. Metric-Aligned Proxy & Camera Representation: unifying physical scale across scenes and authored proxies**

When depth maps and camera translations are normalized per scene with arbitrary scales, the model receives inconsistent signals about how camera motion relates to scene parallax, causing trajectory drift when externally authored proxies are supplied at test time. Proxy2World decouples camera motion from scene geometry while anchoring both in a shared metric coordinate system. Following OmniDirector, camera motion is represented by rendering a fixed 3D spatial grid along the prescribed trajectory; its projected motion encodes pure viewpoint change without specifying target surfaces or appearance.

To enforce a consistent physical scale across training clips that have arbitrary scale estimates, the authors run Depth Anything 3 (DA3) on the first frame to obtain a metric depth reference, compute a sequence-level scale factor, and apply it identically to both sequence depth and camera translations (the same DA3 alignment is applied at inference when a reference frame is available). To feed metric depth through a frozen video VAE without losing scale information, Proxy2World adopts Vision Banana's invertible false-color encoding: a nonlinear transform allocates finer resolution to nearby geometry, followed by a Hilbert-like mapping onto the RGB cube. Because this mapping is fixed across all frames and scenes, observed RGBD depth and rendered proxy depth share an identical latent interface.

**2. Cross-Modal Flow Matching Joint Learning: acquiring structural grounding and geometric refinement from ordinary RGBD videos**

Rather than curating paired proxy-video datasets across every conceivable level of geometric abstraction, Proxy2World trains a single shared DiT on ordinary posed RGBD clips to master two complementary tasks. A frozen video VAE encodes RGB, false-color metric depth, and the camera-grid video into latents; each modality latent is channel-concatenated with the clean camera latent, tokenized by a separate patch embedding, and concatenated along the sequence dimension so the shared DiT predicts modality-specific velocities conditioned on modality-specific noise levels $(t_q, t_h)$, camera latents, and text/reference embeddings.

During training, the two flow-matching tasks are sampled with equal probability, differing only in their noise schedules and loss weights. For depth-conditioned RGB generation, depth stays clean ($t_h = 0$) and only the noisy RGB stream is supervised ($w_q = 1, w_h = 0$), teaching the model to ground scene layout and occlusion strictly in depth. For joint RGBD generation, both RGB and depth are noised synchronously ($t_q = t_h = t$) and supervised equally ($w_q = w_h = 1$), equipping the model with a coupled geometry-appearance prior over realistic 3D scenes.

**3. Proxy-Camera Hybrid Denoising: smoothly trading off proxy adherence and generative refinement in one trajectory**

Running either learned mode alone falls short on coarse proxies: pure depth conditioning transfers blocky proxy artifacts directly into rendered characters, whereas pure camera conditioning loses the intended object placement and motion. Proxy2World composes both modes within a single $N$-step sampling trajectory controlled by a refinement fraction $\tau \in [0, 1]$, switching at step $k_s = \lfloor(1-\tau)N\rfloor$ (noise level $t_s$) while keeping camera-grid conditioning active throughout.

In the early high-noise proxy-grounding stage ($t > t_s$), the encoded proxy depth latent $\mathbf{z}^{h,S}$ is held fixed as a clean condition while RGB denoises from Gaussian noise under the depth-to-RGB mode, locking in global scene layout, object occupancy, and subject trajectories. At the switching point $t = t_s$, the model retains the partially formed RGB latent and initializes the depth state by adding noise to the proxy depth latent at level $t_s$:

$$\mathbf{z}_{t_s}^{h} = (1 - t_s)\mathbf{z}^{h,S} + t_s \bm{\epsilon}^{h}, \qquad \bm{\epsilon}^{h} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

For the remaining steps ($t \le t_s$), depth becomes a generated variable and both streams evolve together under the joint RGBD mode. Releasing the rigid depth constraint after global structure is established allows the model to sculpt coarse primitives into natural character anatomy, textures, and lighting while camera guidance keeps the viewpoint trajectory faithful. Varying $\tau$ continuously interpolates between pure depth conditioning ($\tau = 0$) and pure camera-conditioned joint RGBD generation ($\tau = 1$) using the same checkpoint; the default $\tau^\star = 0.925$ allocates 3 grounding steps and 37 joint refinement steps out of 40 Euler steps.

### Loss & Training
Training uses linear-interpolation cross-modal flow matching. For each modality $m \in \{q, h\}$, a noisy latent $\mathbf{z}_{t_m}^m = (1 - t_m)\mathbf{z}_0^m + t_m \bm{\epsilon}^m$ is paired with target velocity $\mathbf{u}^m = \bm{\epsilon}^m - \mathbf{z}_0^m$ and optimized via:

$$\mathcal{L} = \mathbb{E}\left[\sum_{m \in \{q, h\}} w_m \left\|\mathbf{v}_\theta^m\left(\mathbf{z}_{t_q}^q, \mathbf{z}_{t_h}^h, t_q, t_h; \mathbf{z}^g, \mathbf{c}\right) - \mathbf{u}^m\right\|_2^2\right]$$

Proxy2World is initialized from `Wan2.2-I2V-A14B` with frozen video VAE and text encoder, training only the patch embeddings, DiT blocks, and output projections on 120,624 RGBD clips (81 frames, $480 \times 832$, 16 FPS) from DL3DV, RealEstate10K, and the OmniWorld gameplay dataset. Optimization uses AdamW (learning rate $10^{-5}$, weight decay 0.01) across 48 GPUs for 50,000 / 35,000 steps on the high- and low-noise experts respectively, with 0.5 reference-image dropout to support both T2V and TI2V generation. Inference runs 40-step Euler sampling with flow shift 3.0 and CFG 3.5.

## Key Experimental Results

### Main Results
The authors introduce **ProxyBench** (25 medium- and large-scale scenes, 300 five-second sequences) and evaluate all methods on a 78-sequence subset emphasizing interaction and diverse motion types. Metrics span VIPE-estimated camera translation/rotation errors ($\mathrm{nATE}_t, \mathrm{nATE}_r$), static-region reprojection error (Reproj.), geometric and temporal proxy alignment (Geo. Align / Temp. Align), Gemini-v3.7-flash pairwise win rates for Proxy Adherence and Proxy Refinement (Adh. WR / Ref. WR), and overall human preference rank (10 participants on 10 sequences).

| Method | Control Type | $\mathrm{nATE}_t \downarrow$ | $\mathrm{nATE}_r \downarrow$ | Reproj. $\downarrow$ | Geo. Align $\uparrow$ | Temp. Align $\uparrow$ | Adh. WR (%) $\uparrow$ | Ref. WR (%) $\uparrow$ | Human Rank $\downarrow$ |
|--------|--------------|-----------------------------:|-----------------------------:|---------------------:|----------------------:|-----------------------:|-----------------------:|-----------------------:|------------------------:|
| Lyra 2.0 | Camera | 0.0418 | 0.0413 | 2.171 | 0.4965 | 0.7068 | 32.21 | 39.48 | 10 |
| SCoPE / RAYPE | Camera | 0.1066 | 0.1229 | 4.338 | 0.4508 | 0.5780 | 29.51 | 47.06 | 9 |
| FantasyWorld | Camera | 0.2966 | 0.3472 | 2.449 | 0.4711 | 0.6158 | 36.51 | 50.25 | 7 |
| **Ours (TI2V, $\tau=1$)** | Camera | 0.0681 | 0.0524 | **1.956** | 0.5340 | 0.7033 | 53.55 | 71.44 | 5 |
| VACE-Depth | Depth | 0.0764 | 0.0584 | 6.264 | 0.7576 | 0.7335 | 60.14 | 45.32 | 4 |
| Cosmos-Depth | Depth | 0.0446 | 0.0362 | 3.259 | 0.7713 | 0.7504 | **72.26** | 40.28 | 3 |
| **Ours (T2V, $\tau=0$)** | Depth | **0.0302** | **0.0270** | 2.280 | **0.7749** | **0.7645** | 68.79 | 31.71 | 6 |
| Coarse2Real | Proxy | 0.1637 | 0.3152 | 5.312 | 0.5520 | 0.6616 | 40.03 | 45.21 | 8 |
| **Ours (T2V, $\tau=\tau^\star$)** | Proxy | 0.0863 | 0.0719 | 2.067 | 0.7084 | 0.7126 | 42.81 | 51.30 | 2 |
| **Ours (TI2V, $\tau=\tau^\star$)** | Proxy | 0.0659 | 0.0558 | 2.524 | 0.6795 | 0.7173 | 64.18 | **77.96** | **1** |

### Ablation Study
The table below consolidates the quantitative $\tau$-schedule ablations from Table 1 (all sharing one checkpoint) alongside the component ablations reported in Figure 5(b) (presented as bar charts without exact tabular numbers in the paper).

| Config | $\mathrm{nATE}_t \downarrow$ | Geo. Align $\uparrow$ | Adh. WR (%) $\uparrow$ | Ref. WR (%) $\uparrow$ | Human Rank $\downarrow$ | Note |
|--------|-----------------------------:|----------------------:|-----------------------:|-----------------------:|------------------------:|------|
| Full model (TI2V, $\tau=0.925$) | 0.0659 | 0.6795 | 64.18 | **77.96** | **1** | 3 grounding + 37 joint refinement steps; best overall balance |
| Proxy-only (T2V, $\tau=0$) | **0.0302** | **0.7749** | 68.79 | 31.71 | 6 | Fixed proxy depth throughout; rigid coarse silhouettes hurt refinement |
| Camera-only (TI2V, $\tau=1$) | 0.0681 | 0.5340 | 53.55 | 71.44 | 5 | No proxy grounding; natural visuals but -27.2% geo. alignment and subject drift |
| Mixed T2V ($\tau=0.925$) | 0.0863 | 0.7084 | 42.81 | 51.30 | 2 | Ranks 2nd in human preference even without a reference frame |
| w/o metric scale alignment (Fig. 5b) | Largest camera error | — | — | — | Substantially lower | Per-scene normalization breaks cross-scene physical scale consistency |
| w/o joint RGBD learning (Fig. 5b) | Higher than full model | — | — | — | Lower than full model | Late RGB-only refinement underperforms; joint depth prediction actively aids quality |

### Key Findings
- **Both early grounding and late joint refinement are indispensable**: Adding just 3 proxy-grounding steps to the camera-only TI2V model ($\tau=1 \to 0.925$) boosts geometric alignment by 27.2%, VLM adherence win rate by 10.63 percentage points, and refinement win rate by 6.52 percentage points, moving human preference from rank 5 to rank 1. Conversely, compared with hard depth conditioning (Cosmos-Depth), hybrid denoising raises refinement win rate from 40.28% to 77.96% while maintaining strong adherence (64.18% vs. 72.26%).
- **Zero paired proxy supervision outperforms paired coarse-to-real training**: In the T2V proxy-conditioned setting, Proxy2World cuts translation and rotation errors by 47.3% and 77.2% respectively relative to Coarse2Real, increases geometric alignment by 28.3%, and improves human preference from rank 8 to rank 2.
- **Joint geometry prediction drives refinement quality beyond merely dropping the depth lock**: Replacing late joint RGBD denoising with camera-conditioned RGB-only denoising still releases the fixed proxy constraint, yet degrades both camera accuracy and human preference (Figure 5b). Explicitly co-evolving depth alongside RGB supplies ongoing 3D geometric coherence.
- **Only 7.5% of sampling steps are needed to anchor global structure**: Using $\tau^\star = 0.925$ (3 of 40 Euler steps) is sufficient to lock in scene layout and subject motion, leaving 92.5% of the trajectory to synthesize natural anatomy, textures, and lighting—aligning well with the coarse-to-fine frequency behavior of diffusion trajectories.

## Highlights & Insights
- **Replacing paired data curation with task composition**: Because proxy abstraction levels are open-ended, Proxy2World avoids synthesizing paired proxy-video datasets altogether. Training a single model on two tasks native to ordinary RGBD videos and composing them at inference cleanly sidesteps domain gaps and annotation bottlenecks.
- **Single-knob control over the adherence-creativity spectrum**: Without retraining or adapters, one scalar $\tau$ continuously sweeps from pure camera control to strict depth adherence on the same checkpoint. Creators can tune $\tau$ on the fly depending on how rough or detailed their blockout proxy is.
- **A transferable "ground → noise → jointly refine" inference pattern**: The same hybrid denoising recipe can extend to other coarse spatial controls—such as sketches, semantic layouts, or 3D skeletons—whenever a model is jointly trained for condition-to-RGB and joint condition-RGB generation, mitigating the rigid artifacts typical of hard spatial conditioning.

## Limitations & Future Work
- **Short-horizon clips only**: As noted by the authors, the current model operates on 81-frame (5-second) clips; long-horizon interactive rollouts with persistent world memory remain open future work.
- **Missing tabular numbers for component ablations and modest human-study scale**: Figure 5(b) presents the metric-scale and joint-RGBD ablations only visually without exact numerical tables, and the human preference study covers 10 participants on 10 sequences. In addition, the paper does not quantitatively map optimal $\tau$ values across varying proxy abstraction levels (e.g., primitive boxes vs. medium-poly meshes).
- **Reliance on single-frame metric depth estimation at inference**: Aligning an authored proxy with a reference image depends on DA3 metric depth estimation; scale errors on stylized imagery, wide-angle lenses, or extreme depth ranges could propagate into camera motion inaccuracy. Self-calibrating multi-frame alignment or scale-invariant pose conditioning would reduce this dependency.

## Related Work & Insights
- **vs Coarse2Real / CWM / PWM**: These methods explicitly map coarse simulations or programmable world states to realistic videos, but require paired proxy-video or structured-control training data. Proxy2World learns solely from ordinary posed RGBD videos and generalizes across low-poly, primitive, and incomplete proxies with much lower camera error, though it does not expose explicit per-material or lighting G-buffer controls.
- **vs VACE / Cosmos-Transfer1**: Depth-conditioned video generators achieve very high geometric fidelity to the input depth map (Cosmos-Depth reaches 72.26% VLM adherence win rate), but preserve coarse proxy silhouettes and distort characters when fed simplified blockouts. Proxy2World trades a modest amount of strict depth adherence for a dramatic gain in visual and geometric refinement (77.96% vs. 40.28% refinement win rate).
- **vs FantasyWorld / Lyra 2.0 / SCoPE**: Camera-controlled and joint RGBD world models excel at viewpoint-consistent scene exploration, yet offer no direct interface for creators to choreograph scene layout and dynamic subject interactions. Proxy2World keeps continuous camera-grid guidance while adding early proxy grounding, bridging explorable world models and director-level scene control.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Composing two RGBD-native flow-matching tasks via hybrid denoising is a clean, data-efficient solution to proxy-driven world generation without paired supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong multi-faceted evaluation on the new ProxyBench (operator metrics, VLM win rates, human ranks), though component ablations lack exact tabular numbers and the human study is small.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, concise mathematical formulation, and intuitive qualitative comparisons across baselines and $\tau$ settings.
- Value: ⭐⭐⭐⭐☆ Highly practical paradigm for game pre-visualization, filmmaking, and simulation, offering continuous control over adherence vs. refinement from a single checkpoint.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)
- [\[NeurIPS 2025\] Seeing the Wind from a Falling Leaf](../../NeurIPS2025/video_generation/seeing_the_wind_from_a_falling_leaf.md)
- [\[ICLR 2027\] VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning](vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re.md)
- [\[CVPR 2025\] Dynamic Camera Poses and Where to Find Them](../../CVPR2025/video_generation/dynamic_camera_poses_and_where_to_find_them.md)
- [\[CVPR 2026\] Stand-In: A Lightweight and Plug-and-Play Identity Control for Video Generation](../../CVPR2026/video_generation/stand-in_a_lightweight_and_plug-and-play_identity_control_for_video_generation.md)

</div>

<!-- RELATED:END -->
