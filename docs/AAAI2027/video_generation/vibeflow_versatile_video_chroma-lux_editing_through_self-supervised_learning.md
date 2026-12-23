---
title: >-
  [Paper Note] VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning
description: >-
  [AAAI 2027][Video Generation][Video Editing] VibeFlow learns from unpaired videos and uses residual velocity correction to preserve source structure during reference-guided recoloring and relighting.
tags:
  - AAAI 2027
  - Video Generation
  - Video Editing
  - Relighting
  - Self-Supervised Learning
content_hash: 26381c9a38391494
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning/) for clean math rendering, diagrams, and cross-venue search.

# VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2604.13425](https://arxiv.org/abs/2604.13425)  
**Area**: Video Generation  
**Keywords**: video editing, relighting, recoloring, self-supervised learning, flow matching  
**Web**: [https://en.papernotes.org/AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning/](https://en.papernotes.org/AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning/)  

This note draws on the cached text of arXiv v2 and its supplement. The v2 title adds “Disentangled” before “Self-Supervised Learning”; the arXiv ID is unchanged. The paper lists a [project page](https://lyf1212.github.io/VibeFlow-webpage).

## TL;DR

VibeFlow learns from unpaired videos to recombine source structure and motion with reference color and lighting, then corrects the sampling trajectory with residual velocities, improving both structural fidelity and reference similarity in the DAVIS-val relighting and recoloring comparison.

## Background & Motivation

Turning a daytime shot into a night scene is not the same as turning it into an oil painting. Shadows and colors can change, but fabric folds should not be redrawn, eyes should not move erratically, and object boundaries should not drift as the camera moves. General-purpose editors such as VACE are not specifically designed to enforce this division between appearance and structure, while extending a single-image editor to video requires an additional mechanism for temporal coherence. Specialized methods face a data hurdle too: IC-Light uses over ten million image pairs for image relighting, and paired videos of the same real scene and motion under different lighting are harder to obtain.

Pretrained video generators, however, can already produce lighting and shadows that change with motion. What is missing is a reason for the model to trust the source video's geometry and motion without copying its original lighting. If training simply supplies the original video and its first frame, copying the conditioning inputs can solve reconstruction without teaching the model what should change when the reference changes. Even when the model learns that division, finite-step sampling can still lose fine structure. Learning how to use the conditions and restoring detail at inference time are therefore separate problems.

**Core Idea: Build two conditions from one video, each missing a different kind of cue, use the original video to supervise recomposition, and extract a transferable structural correction from reconstruction error under the original appearance.**

## Method

### Overall Architecture

At training time, Disentangled Self-Supervision creates two complementary conditions to fine-tune the video generation backbone against the original video, with Structural Distortion Consistency as an additional constraint. At inference time, the source video supplies structure and motion, the target reference supplies appearance, and Residual Velocity Correction transfers an estimated correction from original-appearance reconstruction to the target-appearance sampling trajectory. A single-image editor typically supplies the reference by editing the first frame; the video backbone, not the image editor, generates the sequence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training: original video"] --> B["Disentangled<br/>Self-Supervision"]
    B --> C["Structural Distortion<br/>Consistency"]
    B -. Fine-tuning signal .-> D["Trained backbone"]
    C -. Regularization signal .-> D
    D --> E["Residual Velocity<br/>Correction"]
    I["Inference: source video<br/>and target reference"] --> E
    E --> F["Edited video"]
```

### Key Designs

**1. Disentangled Self-Supervision: Remove a different cue from each condition**

Training creates two complementary conditions from the same clip: the video, after color and illumination jitter, supplies structure and motion; the first frame, after structural perturbation, supplies the original appearance. The unperturbed video is the reconstruction target. Color jitter weakens the original photometric cues in the video condition, while elastic deformation disrupts the reference frame's local layout and Gaussian blur weakens its high-frequency detail. Supplement §4 reports a 30% : 70% mixture of Gaussian blur and elastic deformation. Because the original video serves as supervision, there is no need to film or render the same motion under another lighting setup.

In Fig. 2, a fixed variational autoencoder (VAE) encodes the two conditions and the target video. The target latent is noised and the conditioning latents are concatenated along the channel dimension as input to the video diffusion transformer (DiT); the backbone is fine-tuned only through low-rank adaptation (LoRA). Recovering the clean target requires more than the color-shifted video can tell the model about original appearance or the warped or blurred frame can tell it about motion across frames. The inputs make both streams useful, but do not guarantee perfect separation: a shadow boundary, for example, is a lighting cue that can also appear as structure in an edge map.

**2. Structural Distortion Consistency: Keep source color and lighting out of the correction**

The same geometry under warm and cool light can produce different velocity prediction errors. Reusing the source error directly can therefore pull the old color or shadows back into the edit. In §3.4, Eq. (8) constructs two branches from the same video and a color-and-light-perturbed version. The first takes the perturbed clip as its structure condition and the original first frame as its appearance condition. The second takes the original clip as its structure condition and a Gaussian-blurred perturbed first frame as its appearance condition. Each branch subtracts its predicted velocity from the true flow velocity for its own target. The quantities being compared are residuals under two appearances, not two versions of an output that should look identical.

Equation (9) penalizes the squared distance between these residuals and stops gradients through the branch with the perturbed target. That branch provides the comparison signal without the regularizer back-propagating through it to train the model to produce perturbed videos. The aim is to retain distortion shared across appearances, not suppress the lighting changes the output should contain. A purely structural residual is an objective, not a mathematical guarantee.

**3. Residual Velocity Correction: Recover detail using original-appearance reconstruction**

Using the source video's own first frame should ideally reproduce the input, but finite-step ordinary differential equation (ODE) sampling can still let details drift. Since the source clip is known, the model's reconstruction velocity under source conditions can be compared with the straight-line velocity from the clean source latent to noise. In the notation of §3.4, Eqs. (6)–(7), sampling adds that difference to the prediction under target conditions:

$$
V_{\mathrm{res}}^t=(\epsilon-x_0)-V_{\mathrm{recon}}^t,\qquad
V_{\mathrm{edit}}^t+\gamma V_{\mathrm{res}}^t.
$$

Here $x_0$ is the clean source latent, $\epsilon$ is noise, and $\gamma=1$. The original appearance reference is used to estimate $V_{\mathrm{recon}}^t$, and the target reference is used to predict $V_{\mathrm{edit}}^t$. The correction changes the direction of the solver's next step rather than applying a sharpening filter to the output. The paper computes the residual only at selected timesteps and caches it for reuse to reduce additional forward passes.

### A Worked Example

Consider editing a moving shot to give it cool backlighting. A single-image editor first creates the target reference from the first frame. If that edit slightly changes an animal's head angle, the source clip should still determine its silhouette and subsequent motion. During sampling, the target reference supplies the velocity for the cool-backlit edit, while the unedited first frame helps estimate what the original-appearance reconstruction missed. Adding that residual back is meant to recover outlines and local texture, not restore the old color temperature. Main-text Fig. 8(a) illustrates a similar reference mismatch with a bear's head orientation; supplement Fig. 2 shows that a larger mismatch can still place the two-color lighting boundary incorrectly in the first frame.

### Loss & Training

The model linearly interpolates between the clean source latent and Gaussian noise. Under the disentangled conditions, the flow matching term teaches it to predict noise minus the clean latent. The total loss adds the structural distortion consistency term with weight 1 (Eqs. (5), (9)–(10)). The training text is fixed to “high quality lighting and colors,” so the scheme does not depend on per-video editing instructions to distinguish tasks.

The authors fine-tune Wan2.1-Fun-1.3B-Control on 67,520 OpenVid-1M samples, with batch size 8, LoRA rank 128, and a learning rate of $5\times10^{-5}$. Training takes 8 hours on 8 A100-40G GPUs. The experiments use Qwen-Image-Edit or Nano-Banana to produce references; the authors report 3–5 minutes per video for the full pipeline on one A100. Zero-shot here means reusing the same fine-tuned model without task-specific training, not skipping training altogether.

## Key Experimental Results

### Main Results

Main-text §§4.1–4.2 use 60 videos from DAVIS-val. SC is mean squared error between adjacent-frame DINO features; SF is structural similarity (SSIM) between Canny edge maps from source and edited frames; TC measures inter-frame CLIP similarity; MC compares optical flow maps using SSIM; CLIP-I measures CLIP embedding similarity between the reference image and each output frame.

| Main-text Table 1: best baseline for each metric | Metric | Ours | Best baseline score |
|---|---|---:|---:|
| VACE | SC ↓ | 0.0817 | 0.0829 |
| TC-Light | SF ↑ | 0.9402 | 0.9370 |
| Relit-LiVE | TC ↑ | 0.3061 | 0.3034 |
| Relit-LiVE | MC ↑ | 0.9028 | 0.8956 |
| Wan-2.1-1.3B | CLIP-I ↑ | 0.992 | 0.986 |

In the DAVIS-val relighting and recoloring comparison, the full model scores 0.9402 on structural fidelity and 0.992 on reference similarity, both above the best baseline for the respective metric. The best baselines differ by metric. The prose in §4.2 names only two general-purpose baselines, whereas Table 1 also includes VACE; the numbers here follow the table. These metrics are proxies for structure and appearance, not a validation that target lighting is physically accurate.

### Ablation Study

| Supplement Table 1: Config | SC ↓ | SF ↑ | TC ↑ | MC ↑ |
|---|---:|---:|---:|---:|
| Wan baseline | 0.1703 | 0.8329 | 0.2896 | 0.8586 |
| Without residual correction | 0.1103 | 0.9098 | 0.2936 | 0.8991 |
| Without residual consistency | 0.1028 | 0.9219 | 0.2931 | 0.9020 |
| Full model | 0.0817 | 0.9402 | 0.3061 | 0.9028 |

Relative to the full model, removing residual correction costs 0.0304 SF, while removing residual consistency costs 0.0183 SF. TC, however, is lower when consistency is removed, so no single component matters most across all metrics. Main-text Fig. 6 also reports that self-supervised training alone stabilizes overall structure, while details such as the eyes can still drift.

### Key Findings

- In the synthetic reconstruction probe in main-text Table 2, the structural score is $0.9710\pm0.0136$ when deformation is fixed and illumination jitter varies, and $0.9781\pm0.0350$ when illumination jitter is fixed and elastic deformation varies. The means are high under the tested conditions; this does not establish invariance to arbitrary reference mismatches.
- Local object recoloring, low-light enhancement, and day–night translation reuse the same video model and switch the target appearance through the reference. The evidence in main-text §4.3 and the supplement is mostly qualitative, so the relighting and recoloring results should not be read as independent benchmarks for each application.

## Highlights & Insights

- The perturbations change which input the model should trust, rather than making it insensitive to image transforms in general. To transfer this idea to another reference-guided task, first ask whether the desired detail remains reliably available in one stream after it has been disrupted in the other.
- Treating the no-edit case as a reconstruction diagnostic helps estimate a detail correction without access to target video ground truth. The ablations also suggest testing measurable reconstruction residuals and cross-appearance transfer separately: the former do not automatically provide the latter.

## Limitations & Future Work

- Supplement §5 notes that reference quality caps output quality, while ordinary photometric perturbations struggle to cover realistic local shadows and complex lighting interactions. The authors propose finer-grained local augmentations and data with more varied lighting.
- Reference mismatches do not always disappear: the first frame in supplement Fig. 2 inherits a centered red–blue lighting boundary instead of placing it between the hair and face. First-frame alignment and later-frame stability could be evaluated separately rather than summarized by whole-clip similarity.
- Quantitative evidence centers on one 60-video evaluation set. The text cache includes supplementary table values and captions, but not image pixels for direct inspection. The evidence does not establish how performance varies across long shots, references of different quality, or realistic local shadows.

## Related Work & Insights

- **vs FlowPortal**: Both use reconstruction residuals to correct video editing trajectories. FlowPortal takes the residual directly from a frozen generator, while VibeFlow fine-tunes the backbone and regularizes residuals across appearances at the cost of additional training.
- **vs ColorMNet**: ColorMNet uses spatiotemporal feature propagation for reference-based colorization. VibeFlow uses one video generator for both color and lighting edits and checks edges, optical flow, and reference similarity rather than judging whether the output simply matches the target tone.

## Rating

- Novelty: 4/5. Residual correction has precedents; learning cross-appearance correction through swapped conditions is the new part.
- Experimental Thoroughness: 4/5. The paper includes a main comparison, quantitative ablations, and mismatch probes, while other applications rely mostly on examples.
- Writing Quality: 4/5. The roles of training and inference are clear, but the prose and the table differ in their baseline lists.
- Value: 4/5. One backbone handles several appearance edits without collecting paired videos, though inference takes minutes.
